# EfficientSAM3 click-to-segment in the browser

Click an object in a photo and get its mask. EfficientSAM3 TV-M runs fully in your browser through onnxruntime-web, on WebGPU when the browser has it and on WASM otherwise, so there's no server, no API key and no upload.

## Run it

You need the TV-M checkpoint and SAM3's checkpoint (the click head is borrowed from SAM3, see below). From the repo root:

```bash
python sam3/efficientsam3_examples/export_onnx_click.py
```

That writes `web/models/image_encoder.onnx` and `web/models/click_decoder.onnx`. Then serve the folder:

```bash
python web/serve.py
```

and open http://localhost:8000. Plain `python -m http.server` works too, but `serve.py` adds the two headers that let WASM use threads, so the WASM fallback is a lot faster with it.

Click to include. To exclude, switch to Exclude, or shift-click or right-click. Drag for a box. The best of 3 candidate masks shows first and "Next mask" cycles through the others.

## Quality

Measured on 10 Wikimedia photos with 47 single clicks, scoring each mask by IoU against SAM3's own mask, so the numbers favor SAM3:

| | SAM3 | TV-M |
|---|---|---|
| Click IoU, large objects | 0.75 | 0.75 |
| Click IoU, small objects | 0.87 | 0.56 |
| Image encoder (PyTorch, Apple M5) | 1.90 s | 0.26 s |

TV-M is as good as SAM3 on large objects, but it's clearly worse on small ones, where edges get blobby and tiny things lose to their neighbors. Use it for big things, and expect to add a negative click or a box on small ones.

## Speed

Chrome on an Apple M5, served from localhost, median of 5 runs:

| | WebGPU | WASM |
|---|---|---|
| Encode one image | 0.44 s | 1.8 s |
| Decode one click | 20 ms | 35 ms |

The first click after the page loads takes longer (around 0.4 s on WebGPU) because the GPU shaders compile then. Both backends download the same files, 118 MB for the encoder and 17 MB for the decoder, once per browser, since they're kept in the Cache API afterwards.

An fp16 encoder would halve the download, but on WebGPU it changed one of our 15 test masks too much (IoU 0.95 against the fp32 one), so the demo ships fp32 everywhere. `--fp16-encoder` still exports it if you want to try.

## How it works

The image goes through the encoder once, and every click only runs the small decoder on the cached features. Both run in a Web Worker, so the page stays responsive while an image encodes.

TV-M ships without a click head. Its TinyViT trunk outputs the same 1024×72×72 features as SAM3's ViT-H, so SAM3's SAM2-style neck, prompt encoder and mask decoder load into it with no missing weights, and that's what the export script does before exporting.

## Does the browser match PyTorch?

Yes, and there are tests for it.

- ONNX against PyTorch (`sam3/efficientsam3_examples/test_onnx_click_parity.py`): the 47 clicks reach a mean mask IoU of 0.99999. Negative clicks, boxes, box plus click, 6 mixed points, refining with the previous mask and a click on the far corner all reach 0.9998 or more, on a landscape and a portrait image.
- Browser against Python ONNX (`web/test/parity.spec.js`): the preprocessed pixels differ by 6e-6 on average, and every shown mask reaches IoU 0.9995 or more on both WASM and WebGPU.

To run them:

```bash
python -m pytest sam3/efficientsam3_examples/test_onnx_click_parity.py
```

```bash
python sam3/efficientsam3_examples/make_web_fixtures.py
```

```bash
cd web && npm install && npx playwright install chromium && npx playwright test
```

The WebGPU test opens a real Chrome window, because headless Chrome on macOS gets no GPU.

## License

- The weights fall under Meta's [SAM License](SAM_LICENSE), because the click head comes straight from SAM3 and the TV-M encoder is distilled from it. Anyone redistributing the ONNX files has to pass the license and its use restrictions on.
- The repo root declares Apache-2.0, while the `sam3/` package this builds on is under the SAM License.

Sample photos are from Wikimedia Commons, see [samples/CREDITS.md](samples/CREDITS.md).
