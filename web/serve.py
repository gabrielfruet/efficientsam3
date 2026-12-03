"""Serve this folder with the headers onnxruntime-web needs for WASM threads.

    python serve.py [port]     # default 8000, then open http://localhost:8000
"""

import functools
import http.server
import os
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Cross-origin isolation unlocks SharedArrayBuffer, which WASM threads need.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    handler = functools.partial(Handler, directory=os.path.dirname(os.path.abspath(__file__)))
    print(f"http://localhost:{port}")
    http.server.ThreadingHTTPServer(("localhost", port), handler).serve_forever()
