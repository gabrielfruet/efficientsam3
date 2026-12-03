#!/usr/bin/env python3
"""Write the reference outputs the browser parity tests (web/test/parity.spec.js) compare against.

    python sam3/efficientsam3_examples/make_web_fixtures.py --onnx-dir web/models --out web/test/fixtures

Every expected value comes from the Python ONNX graphs, which test_onnx_click_parity.py
already checks against PyTorch. Files are float32 little-endian, row-major.
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SAMPLES = "web/samples"
SIZE = 1008


def P(x, y, label=1):
    return {"x": x, "y": y, "label": label}


# Hand-picked from SAM3's text masks on these images (van, bicycle, apples, price tags).
# portrait_fruit.png is fruit_0.jpg transposed, so a tall image is covered too.
PROMPTS = [
    dict(image="bicycles_0.jpg", name="neg", points=[P(841, 96), P(1200, 150, 0)]),
    dict(image="bicycles_0.jpg", name="box", points=[], box=[747, 14, 1066, 195]),
    dict(image="bicycles_0.jpg", name="box_pos", points=[P(268, 177)], box=[245, 133, 354, 197]),
    dict(image="bicycles_0.jpg", name="multi", points=[P(841, 96), P(900, 150), P(800, 60),
                                                       P(1200, 150, 0), P(268, 177, 0), P(600, 400, 0)]),
    dict(image="bicycles_0.jpg", name="refine", first=[P(841, 96)], points=[P(841, 96), P(1000, 150)]),
    dict(image="bicycles_0.jpg", name="edge", points=[P(1279, 856)]),
    dict(image="portrait_fruit.png", name="neg", points=[P(442, 1046), P(357, 987, 0)]),
    dict(image="portrait_fruit.png", name="box", points=[], box=[580, 392, 811, 569]),
    dict(image="portrait_fruit.png", name="box_pos", points=[P(442, 1046)], box=[350, 965, 627, 1181]),
    dict(image="portrait_fruit.png", name="multi", points=[P(807, 209), P(739, 688), P(125, 1135),
                                                           P(662, 166, 0), P(489, 339, 0), P(621, 519, 0)]),
    dict(image="portrait_fruit.png", name="refine", first=[P(621, 519)], points=[P(621, 519), P(700, 480)]),
    dict(image="portrait_fruit.png", name="edge", points=[P(850, 1279)]),
]


def load_image(name):
    if name == "portrait_fruit.png":
        return Image.open(os.path.join(SAMPLES, "fruit_0.jpg")).convert("RGB").transpose(Image.Transpose.TRANSPOSE)
    return Image.open(os.path.join(SAMPLES, name)).convert("RGB")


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


def main(onnx_dir, out):
    import onnxruntime as ort
    import torch
    from torchvision.transforms import v2

    from sam3.model.sam3_image_processor import Sam3Processor
    from test_onnx_click_parity import decoder_feed

    os.makedirs(out, exist_ok=True)
    transform = Sam3Processor(None, device="cpu").transform
    enc, dec = (ort.InferenceSession(f"{onnx_dir}/{f}.onnx") for f in ("image_encoder", "click_decoder"))
    clicks = [c for c in json.load(open("web/test/clicks.json")) if c["image"] == "bicycles_0.jpg"][:3]
    cases = [dict(image=c["image"], name=f"click{i}", points=[P(c["x"], c["y"])]) for i, c in enumerate(clicks)]
    cases += PROMPTS
    feats, written = {}, []
    for name in sorted({c["image"] for c in cases}):
        img = load_image(name)
        if name.endswith(".png"):
            img.save(os.path.join(out, name))
        pixels = transform(v2.functional.to_image(img)).unsqueeze(0).numpy()
        pixels.astype("<f4").tofile(os.path.join(out, f"{name}.pixel_values.bin"))
        feats[name] = (img.size, enc.run(None, {"pixel_values": pixels}))

    def decode(case, points, mask=None):
        (w, h), f = feats[case["image"]]
        coords, labels = to_decoder_inputs(points, case.get("box"), w, h)
        low, ious = dec.run(None, decoder_feed(f, coords, labels, mask))
        return low[0], ious[0]

    for case in cases:
        mask = None
        if case.get("first"):
            low, ious = decode(dict(case, box=None), case["first"])
            mask = low[int(np.argmax(ious))][None, None]
        low, ious = decode(case, case["points"], mask)
        key = f'{case["image"]}.{case["name"]}'
        low.astype("<f4").tofile(os.path.join(out, f"{key}.low_res.bin"))
        (w, h), _ = feats[case["image"]]
        written.append(dict(key=key, image=case["image"], width=w, height=h, points=case["points"],
                            box=case.get("box"), first=case.get("first"), ious=ious.tolist()))
    json.dump(written, open(os.path.join(out, "cases.json"), "w"), indent=1)
    print(f"wrote {len(written)} cases to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default="web/models")
    ap.add_argument("--out", default="web/test/fixtures")
    a = ap.parse_args()
    main(a.onnx_dir, a.out)
