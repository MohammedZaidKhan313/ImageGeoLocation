#!/usr/bin/env python3
"""
Local Web App for GeoCLIP Image Geolocation.
Provides a drag-and-drop browser UI + JSON prediction API on localhost.
"""
import argparse
import base64
import errno
import io
import json
import mimetypes
import os
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image

import config
import inference as infer_utils


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
SAMPLE_FILES = ("latvia.webp", "PICT-College-Building-Pune.jpg")


def _format_dms(deg: float, is_lat: bool) -> str:
    d = int(abs(deg))
    m = int((abs(deg) - d) * 60)
    s = (abs(deg) - d - m / 60.0) * 3600.0
    hemi = ("N" if deg >= 0 else "S") if is_lat else ("E" if deg >= 0 else "W")
    return f"{d}°{m}'{s:.1f}\"{hemi}"


class ModelRunner:
    """Thread-safe wrapper around the loaded GeoCLIP model."""

    def __init__(self, checkpoint_path: str, device_str: str):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}\n"
                "Place best_model.pt in outputs/checkpoints/ or pass --checkpoint."
            )
        self.device = torch.device(device_str)
        self.checkpoint_path = checkpoint_path
        self.lock = threading.Lock()

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.epoch = ckpt.get("epoch")
        self.val_median_km = ckpt.get("val_median_km")
        del ckpt

        self.net = infer_utils.load_model(checkpoint_path, self.device)
        self.transform = infer_utils.get_inference_transform()

    def predict_pil(self, img: Image.Image) -> dict:
        rgb = img.convert("RGB")
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with self.lock, torch.no_grad():
            pred = self.net(tensor)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        lat, lon = pred[0].cpu().tolist()
        return {
            "lat": lat,
            "lon": lon,
            "dms_lat": _format_dms(lat, True),
            "dms_lon": _format_dms(lon, False),
            "maps_url": f"https://maps.google.com/?q={lat:.6f},{lon:.6f}",
            "inference_ms": round(elapsed_ms, 2),
            "epoch": self.epoch,
            "val_median_km": round(float(self.val_median_km), 2)
            if isinstance(self.val_median_km, (int, float))
            else None,
            "device": str(self.device),
        }


def make_handler(runner: ModelRunner):
    available_samples = [
        name for name in SAMPLE_FILES if os.path.isfile(os.path.join(BASE_DIR, name))
    ]

    class GeoCLIPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            # Clean concise request logs
            sys.stdout.write(f"[{self.address_string()}] {format % args}\n")

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: str):
            if not os.path.isfile(file_path):
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            ctype, _ = mimetypes.guess_type(file_path)
            with open(file_path, "rb") as f:
                data = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                return self._send_file(os.path.join(STATIC_DIR, "index.html"))
            if path == "/api/info":
                return self._send_json({
                    "status": "ok",
                    "epoch": runner.epoch,
                    "val_median_km": round(float(runner.val_median_km), 2)
                    if isinstance(runner.val_median_km, (int, float))
                    else None,
                    "device": str(runner.device),
                    "checkpoint": os.path.basename(runner.checkpoint_path),
                    "samples": available_samples,
                })
            if path.startswith("/samples/"):
                name = os.path.basename(path[len("/samples/"):])
                if name in available_samples:
                    return self._send_file(os.path.join(BASE_DIR, name))
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/predict":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)

            if length <= 0 or length > 25 * 1024 * 1024:
                return self._send_json(
                    {"error": "Image payload must be between 1 byte and 25 MB"},
                    HTTPStatus.BAD_REQUEST,
                )

            raw_body = self.rfile.read(length)
            content_type = (self.headers.get("Content-Type") or "").lower()

            try:
                if "application/json" in content_type:
                    data = json.loads(raw_body.decode("utf-8"))
                    if "sample" in data:
                        sample_name = os.path.basename(data["sample"])
                        if sample_name not in available_samples:
                            return self._send_json({"error": "Unknown sample"}, HTTPStatus.BAD_REQUEST)
                        img = Image.open(os.path.join(BASE_DIR, sample_name))
                    elif "image_base64" in data:
                        b64 = data["image_base64"].split(",", 1)[-1]
                        img = Image.open(io.BytesIO(base64.b64decode(b64)))
                    else:
                        return self._send_json(
                            {"error": "JSON must contain 'sample' or 'image_base64'"},
                            HTTPStatus.BAD_REQUEST,
                        )
                else:
                    # Raw image bytes (from drag-and-drop / File upload)
                    img = Image.open(io.BytesIO(raw_body))

                result = runner.predict_pil(img)
                return self._send_json(result, HTTPStatus.OK)
            except Exception as exc:
                return self._send_json({"error": f"Prediction failed: {exc}"}, HTTPStatus.BAD_REQUEST)

    return GeoCLIPHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def _bind_server(host: str, preferred_port: int, handler_cls, max_tries: int = 20):
    for offset in range(max_tries):
        port = preferred_port + offset
        try:
            server = ReusableThreadingHTTPServer((host, port), handler_cls)
            if offset > 0:
                print(f"Port {preferred_port} was in use; using port {port} instead.")
            return server, port
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, 48, 98) and offset < max_tries - 1:
                continue
            raise


def main():
    parser = argparse.ArgumentParser(description="GeoCLIP Drag-and-Drop Web App")
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=os.path.join(config.CHECKPOINT_DIR, "best_model.pt"),
        help="Path to GeoCLIP checkpoint (.pt)",
    )
    parser.add_argument("-d", "--device", default=config.DEVICE, help="Device (cuda/mps/cpu)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Preferred bind port (auto-increments if busy)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    print("Loading GeoCLIP model...")
    runner = ModelRunner(args.checkpoint, args.device)
    server, port = _bind_server(args.host, args.port, make_handler(runner))

    url = f"http://{args.host}:{port}"
    print(f"\nGeoCLIP Web App running at {url}")
    print("Press Ctrl+C to stop.\n")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
