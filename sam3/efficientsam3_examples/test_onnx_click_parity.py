"""ONNX click path vs PyTorch.

    python sam3/efficientsam3_examples/export_onnx_click.py
    python -m pytest sam3/efficientsam3_examples/test_onnx_click_parity.py -v
"""

import os

import numpy as np
import onnxruntime as ort

ONNX_DIR = os.environ.get("ONNX_DIR", "web/models")


def decoder_feed(feats, coords, labels, mask=None):
    return {
        "image_embed": feats[0],
        "high_res_feats_0": feats[1],
        "high_res_feats_1": feats[2],
        "point_coords": coords.astype(np.float32),
        "point_labels": labels.astype(np.float32),
        "mask_input": np.zeros((1, 1, 288, 288), np.float32) if mask is None else mask.astype(np.float32),
        "has_mask_input": np.array([0.0 if mask is None else 1.0], np.float32),
    }


def test_default_checkpoint_follows_backbone():
    from export_onnx_click import default_checkpoint

    for backbone in ("tinyvit", "efficientvit", "repvit"):
        assert default_checkpoint(backbone).endswith(f"efficientsam3_ft/efficientsam3_{backbone}.pt")


def test_graphs_have_expected_io():
    enc = ort.InferenceSession(f"{ONNX_DIR}/image_encoder.onnx")
    dec = ort.InferenceSession(f"{ONNX_DIR}/click_decoder.onnx")
    assert [i.name for i in enc.get_inputs()] == ["pixel_values"]
    outs = enc.run(None, {"pixel_values": np.zeros((1, 3, 1008, 1008), np.float32)})
    assert [o.shape for o in outs] == [(1, 256, 72, 72), (1, 32, 288, 288), (1, 64, 144, 144)]
    for n in (1, 5):  # N is dynamic
        m, iou = dec.run(None, decoder_feed(outs, np.full((1, n, 2), 500, np.float32), np.ones((1, n), np.float32)))
        assert m.shape == (1, 3, 288, 288) and iou.shape == (1, 3)
        assert np.abs(m).max() <= 32.0


# --- PyTorch parity: upstream predict_inst (CPU, hole filling off) vs the two ONNX graphs ---
import json  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

from make_web_fixtures import PROMPTS, load_image, to_decoder_inputs  # noqa: E402

CKPT = os.environ.get("TVM_CKPT", "../checkpoints/efficientsam3_ft/efficientsam3_tinyvit.pt")
SAM3_CKPT = os.environ.get("SAM3_CKPT", "../checkpoints/sam3/sam3.pt")


@pytest.fixture(scope="module")
def ref():
    if not (os.path.exists(CKPT) and os.path.exists(SAM3_CKPT)):
        pytest.skip("checkpoints not found")
    from export_onnx_click import build_click_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_click_model("tinyvit", CKPT, SAM3_CKPT)
    model.inst_interactive_predictor._transforms.max_hole_area = 0  # JS does no hole filling
    proc = Sam3Processor(model, device="cpu")
    sessions = [ort.InferenceSession(f"{ONNX_DIR}/{f}.onnx") for f in ("image_encoder", "click_decoder")]
    return model, proc, sessions, {}


def encode_both(ref, name):
    model, proc, (enc, _), cache = ref
    if name not in cache:
        img = load_image(name)
        pixels = proc.transform(v2.functional.to_image(img)).unsqueeze(0).numpy()
        cache.clear()
        cache[name] = (img.size, proc.set_image(img), enc.run(None, {"pixel_values": pixels}))
    return cache[name]


def run_both(ref, name, points, box=None, mask=None):
    """Full-res masks (3,H,W) bool and IoU predictions (3,) from PyTorch and from ONNX."""
    model, _, (_, dec), _ = ref
    (w, h), state, feats = encode_both(ref, name)
    pts = np.array([[p["x"], p["y"]] for p in points], np.float32) if points else None
    lbl = np.array([p["label"] for p in points]) if points else None
    with torch.inference_mode():
        t_masks, t_iou, t_low = model.predict_inst(
            state, point_coords=pts, point_labels=lbl, box=None if box is None else np.array(box, np.float32),
            mask_input=None if mask is None else mask[None], multimask_output=True, return_logits=True)
    coords, labels = to_decoder_inputs(points, box, w, h)
    o_low, o_iou = dec.run(None, decoder_feed(feats, coords, labels, None if mask is None else mask[None, None]))
    o_masks = F.interpolate(torch.from_numpy(o_low), (h, w), mode="bilinear", align_corners=False)[0].numpy()
    return (t_masks > 0, t_iou, t_low), (o_masks > 0, o_iou[0], o_low[0])


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else np.logical_and(a, b).sum() / union


@pytest.mark.parametrize("name", ["bicycles_0.jpg", "portrait_fruit.png"])
def test_encoder_features_match_pytorch(ref, name):
    model = ref[0]
    captured = {}
    predictor = model.inst_interactive_predictor
    original = predictor.predict
    predictor.predict = lambda **kw: (captured.update(predictor._features), original(**kw))[1]
    try:
        run_both(ref, name, [{"x": 10, "y": 10, "label": 1}])
    finally:
        predictor.predict = original
    torch_feats = [captured["image_embed"], *captured["high_res_feats"]]
    for t, o in zip(torch_feats, encode_both(ref, name)[2]):
        np.testing.assert_allclose(o, t.numpy(), atol=1e-3, rtol=1e-3)


def test_47_clicks_match_pytorch(ref):
    clicks = json.load(open("web/test/clicks.json"))
    ious, iou_diffs = [], []
    for c in sorted(clicks, key=lambda c: c["image"]):
        (tm, ti, _), (om, oi, _) = run_both(ref, c["image"], [{"x": c["x"], "y": c["y"], "label": 1}])
        assert tm.any(axis=(1, 2)).all(), f"empty reference mask for {c}"
        ious += [iou(tm[k], om[k]) for k in range(3)]
        iou_diffs.append(np.abs(ti - oi).max())
    print(f"47 clicks: mean IoU {np.mean(ious):.5f}, min {np.min(ious):.5f}, max iou-pred diff {max(iou_diffs):.2e}")
    assert len(ious) == 47 * 3
    assert np.mean(ious) >= 0.98 and np.min(ious) >= 0.90
    assert max(iou_diffs) <= 1e-3


@pytest.mark.parametrize("case", PROMPTS, ids=lambda c: f'{c["image"]}:{c["name"]}')
def test_prompt_kinds_match_pytorch(ref, case):
    mask = None
    if case.get("first"):  # refine: feed the first prompt's best low-res logits back in
        (_, ti, tl), _ = run_both(ref, case["image"], case["first"])
        mask = tl[int(np.argmax(ti))]
    (tm, _, _), (om, _, _) = run_both(ref, case["image"], case["points"], case.get("box"), mask)
    ious = [iou(tm[k], om[k]) for k in range(3)]
    print(f'{case["name"]}: {np.round(ious, 4)}, mask px {tm.sum((1, 2))}')
    assert tm.any(axis=(1, 2)).all(), "empty reference mask makes IoU meaningless"
    assert np.mean(ious) >= 0.98
