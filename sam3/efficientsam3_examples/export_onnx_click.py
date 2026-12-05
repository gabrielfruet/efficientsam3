#!/usr/bin/env python3
"""
Export EfficientSAM3's click path (points/boxes -> one object) to ONNX as two graphs:

  1. image_encoder.onnx : pixel_values [1,3,1008,1008] -> image_embed, high_res_feats_0, high_res_feats_1
                          Run once per image.
  2. click_decoder.onnx : the three features + points/labels + previous mask -> 3 candidate
                          low-res mask logits [1,3,288,288] + their predicted IoUs [1,3].
                          Run on every click.

The stage-3 students ship no click head. Their trunks emit the same 1024x72x72 features as
SAM3's ViT-H, so SAM3's SAM2-style neck, prompt encoder and mask decoder load into them with
zero missing keys (`borrow_click_head`). Those weights fall under Meta's SAM License.

The resolution is fixed at 1008 because the positional encoding is cached for it (see
export_onnx_open_vocab.py). Preprocessing stays outside the graph: resize to 1008x1008
without keeping the aspect ratio, then (x/255 - 0.5) / 0.5.

Both graphs stay fp32. An fp16 encoder would halve the download, but on WebGPU it missed the
browser parity bar (mask IoU 0.95 on one of 15 cases, even with LayerNorm/Softmax kept fp32).

Usage:
    python sam3/efficientsam3_examples/export_onnx_click.py                       # TV-M
    python sam3/efficientsam3_examples/export_onnx_click.py --backbone efficientvit   # EV-M
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sam3.model_builder import build_efficientsam3_image_model  # noqa: E402

SIZE = 1008
LOW_RES = 288  # decoder mask logits are SIZE / 3.5
BACKBONES = {"tinyvit": "11m", "efficientvit": "b1", "repvit": "m1.1"}
SAM3_CHECKPOINT = "../checkpoints/sam3/sam3.pt"


def default_checkpoint(backbone: str) -> str:
    """Where the stage-3 checkpoint for a backbone lands when downloaded next to this repo."""
    return f"../checkpoints/efficientsam3_ft/efficientsam3_{backbone}.pt"


def borrow_click_head(model, sam3_checkpoint: str) -> int:
    """Copy SAM3's sam2 neck + tracker (SAM click head) weights into a student model."""
    sd = torch.load(sam3_checkpoint, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    msd = model.state_dict()
    take = {}
    for k, v in sd.items():
        k2 = k.replace("detector.", "")
        if "sam2_convs" in k2 and k2 in msd:
            take[k2] = v
        elif k.startswith("tracker."):
            k3 = k.replace("tracker.", "inst_interactive_predictor.model.")
            if k3 in msd:
                take[k3] = v
    missing = [k for k in msd if ("sam2_convs" in k or k.startswith("inst_interactive_predictor")) and k not in take]
    if missing:
        raise RuntimeError(f"click head incomplete, {len(missing)} keys missing, e.g. {missing[:3]}")
    model.load_state_dict(take, strict=False)
    return len(take)


def build_click_model(backbone: str, checkpoint: str, sam3_checkpoint: str, device="cpu"):
    model = build_efficientsam3_image_model(
        checkpoint_path=checkpoint, backbone_type=backbone, model_name=BACKBONES[backbone],
        text_encoder_type="MobileCLIP-S0", text_encoder_context_length=16,
        load_from_HF=False, device=device, enable_inst_interactivity=True,
    )
    print(f"borrowed {borrow_click_head(model, sam3_checkpoint)} click-head tensors from SAM3")
    return model.to(device).eval()


class ImageEncoder(nn.Module):
    """Trunk + sam2 neck, plus the steps Sam3Processor.set_image and Sam3Image.predict_inst
    apply before the decoder. Kept in the graph so no client can forget them."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        tracker = model.inst_interactive_predictor.model
        self.conv_s0 = tracker.sam_mask_decoder.conv_s0
        self.conv_s1 = tracker.sam_mask_decoder.conv_s1
        self.no_mem_embed = tracker.no_mem_embed

    def forward(self, pixel_values):
        fpn = self.backbone.forward_image(pixel_values)["sam2_backbone_out"]["backbone_fpn"]
        image_embed = fpn[2] + self.no_mem_embed.view(1, -1, 1, 1)
        return image_embed, self.conv_s0(fpn[0]), self.conv_s1(fpn[1])


class ClickDecoder(nn.Module):
    """Prompt encoder + mask decoder, always returning the 3 multimask candidates."""

    def __init__(self, model):
        super().__init__()
        tracker = model.inst_interactive_predictor.model
        self.prompt_encoder = tracker.sam_prompt_encoder
        self.mask_decoder = tracker.sam_mask_decoder

    def forward(self, image_embed, high_res_feats_0, high_res_feats_1,
                point_coords, point_labels, mask_input, has_mask_input):
        pe = self.prompt_encoder
        # PyTorch passes boxes as points with labels 2/3, so boxes is always None there: pad=True.
        sparse = pe._embed_points(point_coords, point_labels, pad=True)
        has = has_mask_input.view(1, 1, 1, 1)
        dense = has * pe._embed_masks(mask_input) + (1 - has) * pe.no_mask_embed.weight.view(1, -1, 1, 1)
        masks, iou, _, _ = self.mask_decoder(
            image_embeddings=image_embed, image_pe=pe.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=True, repeat_image=False,
            high_res_features=[high_res_feats_0, high_res_feats_1],
        )
        # The predictor returns clamped logits, and the refine path feeds them back as mask_input.
        return torch.clamp(masks, -32.0, 32.0), iou


def to_decoder_inputs(points, box, w, h):
    """Box corners first (labels 2, 3), then points; coords scaled to the 1008x1008 input."""
    xy, labels = [], []
    if box is not None:
        x0, y0, x1, y1 = box
        xy += [[min(x0, x1), min(y0, y1)], [max(x0, x1), max(y0, y1)]]
        labels += [2, 3]
    xy += [[p["x"], p["y"]] for p in points]
    labels += [p["label"] for p in points]
    coords = np.array(xy, np.float32) * np.array([SIZE / w, SIZE / h], np.float32)
    return coords[None], np.array(labels, np.float32)[None]


def decoder_feed(feats, coords, labels, mask=None):
    """click_decoder.onnx inputs: the encoder's 3 outputs, a prompt, and optionally a mask to refine."""
    return {
        "image_embed": feats[0],
        "high_res_feats_0": feats[1],
        "high_res_feats_1": feats[2],
        "point_coords": coords.astype(np.float32),
        "point_labels": labels.astype(np.float32),
        "mask_input": np.zeros((1, 1, LOW_RES, LOW_RES), np.float32) if mask is None else mask.astype(np.float32),
        "has_mask_input": np.array([0.0 if mask is None else 1.0], np.float32),
    }


def export(backbone: str, checkpoint: str, sam3_checkpoint: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    model = build_click_model(backbone, checkpoint, sam3_checkpoint)
    encoder, decoder = ImageEncoder(model).eval(), ClickDecoder(model).eval()
    enc_path, dec_path = os.path.join(out_dir, "image_encoder.onnx"), os.path.join(out_dir, "click_decoder.onnx")
    with torch.no_grad():
        pixels = torch.randn(1, 3, SIZE, SIZE)
        feats = encoder(pixels)
        torch.onnx.export(encoder, (pixels,), enc_path, input_names=["pixel_values"],
                          output_names=["image_embed", "high_res_feats_0", "high_res_feats_1"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        prompt = (torch.tensor([[[500.0, 400.0], [600.0, 300.0]]]), torch.tensor([[1.0, 0.0]]),
                  torch.zeros(1, 1, LOW_RES, LOW_RES), torch.zeros(1))
        torch.onnx.export(decoder, (*feats, *prompt), dec_path,
                          input_names=["image_embed", "high_res_feats_0", "high_res_feats_1",
                                       "point_coords", "point_labels", "mask_input", "has_mask_input"],
                          output_names=["low_res_masks", "iou_predictions"],
                          dynamic_axes={"point_coords": {1: "num_points"}, "point_labels": {1: "num_points"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    for p in (enc_path, dec_path):
        print(f"saved {p} ({os.path.getsize(p) / 1e6:.1f} MB)")
    return enc_path, dec_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backbone", choices=BACKBONES, default="tinyvit")
    ap.add_argument("--checkpoint", help="default: ../checkpoints/efficientsam3_ft/efficientsam3_<backbone>.pt")
    ap.add_argument("--sam3-checkpoint", default=SAM3_CHECKPOINT)
    ap.add_argument("--output-dir", default="web/models")
    a = ap.parse_args()
    export(a.backbone, a.checkpoint or default_checkpoint(a.backbone), a.sam3_checkpoint, a.output_dir)
