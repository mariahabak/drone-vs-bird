"""Demo web page: upload a photo, get "drone" or "bird", slide the distance.

Author: Mariah Habak. Uses only the Python standard library web server.

    python demo/app.py                       # uses configs/demo.json
    python demo/app.py --model results/resnet18_distance/seed_0/model.pt

then open http://127.0.0.1:8000 in a browser.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from dronebird.predictor import DroneBirdPredictor  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 15 * 1024 * 1024


def make_handler(predictor: DroneBirdPredictor, sizes: list[int]):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/info":
                self._json({"model": predictor.model_name, "sizes": sizes})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/predict":
                return self._send(404, b"not found", "text/plain")
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_UPLOAD:
                return self._json({"error": "picture too large"}, 413)
            try:
                body = json.loads(self.rfile.read(length))
                data = body["image"].split(",", 1)[-1]
                image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
                size = int(body.get("size", 0))
                result = predictor.predict(image, size)
            except Exception as error:  # report the problem to the page
                return self._json({"error": str(error)}, 400)
            self._json({
                "label": result["label"], "confidence": result["confidence"],
                "probabilities": result["probabilities"], "size_px": size,
                "shown": predictor.to_data_url(result["shown"]),
                "heatmap": predictor.to_data_url(predictor.overlay(result["shown"], result["heatmap"])),
            })

        def _json(self, payload: dict, status: int = 200) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args) -> None:
            sys.stderr.write("demo: " + fmt % args + "\n")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "demo.json"))
    parser.add_argument("--model", default=None, help="overrides model_path of the config")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    model_path = Path(args.model or config["model_path"])
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}\nTrain it first (see README) or pass --model.")
    predictor = DroneBirdPredictor(model_path)
    port = args.port or config.get("port", 8000)
    server = ThreadingHTTPServer((config.get("host", "127.0.0.1"), port),
                                 make_handler(predictor, config.get("sizes", [0, 48, 32, 24, 16])))
    print(f"Demo running with {predictor.model_name}: http://{server.server_address[0]}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
