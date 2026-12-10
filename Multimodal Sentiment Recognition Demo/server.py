#!/usr/bin/env python3
"""Local GRC demo server. Run with Python 3.10+; torch enables feature inference."""
import argparse
import json
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "data/datasets.json").read_text())
SOCIAL = {row["id"]: row for row in DATA["social"]["records"]}
ENGINE = None
DASCO_ENGINE = None
RAW_ENGINE = None
DASCO_ROOT = os.environ.get("DASCO_RUN_ROOT")
ENGINE_LOCK = threading.Lock()

def get_engine():
    global ENGINE
    if ENGINE is None:
        from backend.model import FeatureEngine
        ENGINE = FeatureEngine(ROOT)
    return ENGINE

def get_dasco():
    global DASCO_ENGINE
    if not DASCO_ROOT:
        raise FileNotFoundError("DASCO_RUN_ROOT is not configured")
    if DASCO_ENGINE is None:
        from backend.dasco import DascoEngine
        DASCO_ENGINE = DascoEngine(DASCO_ROOT)
    return DASCO_ENGINE

def raw_available():
    return bool(os.environ.get("QWEN_PYTHON") and os.environ.get("QWEN_MODEL_PATH") and (ROOT/"models/qwen_transfer_seed1200.pt").is_file())

def get_raw():
    global RAW_ENGINE
    if not raw_available():
        raise FileNotFoundError("Qwen raw-image model is not configured")
    if RAW_ENGINE is None or RAW_ENGINE.process.poll() is not None:
        from backend.raw_client import RawClient
        RAW_ENGINE = RawClient(ROOT)
    return RAW_ENGINE

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, status, value):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/health":
            import importlib.util
            return self.send_json(200, {
                "feature_inference": importlib.util.find_spec("torch") is not None,
                "full_image_inference": raw_available(),
                "dasco_inference": bool(DASCO_ROOT and (Path(DASCO_ROOT)/"demo_index.json").exists() and (Path(DASCO_ROOT)/"final_lock_verification.json").exists()),
                "mainline": "GRC (DASCO) retrained seed 1200; live backbone with cached image tokens",
                "feature_model": "Qwen frozen-feature adapter, seed 701",
            })
        if path == "/api/targets":
            record_id = parse_qs(urlsplit(self.path).query).get("id", [""])[0]
            if record_id not in SOCIAL:
                return self.send_json(422, {"error": "Unknown record"})
            try:
                with ENGINE_LOCK:
                    options = get_dasco().target_options(record_id)
                return self.send_json(200, {"targets": options})
            except (ImportError, FileNotFoundError) as error:
                return self.send_json(503, {"error": str(error)})
            except Exception:
                return self.send_json(500, {"error": "Unable to load target scopes"})
        if path == "/api/datasets":
            return self.send_json(200, DATA)
        if path.startswith("/api/"):
            return self.send_json(404, {"error": "Unknown endpoint"})
        # Serve only demo assets, never model weights, server code or directories.
        relative = path.lstrip("/") or "index.html"
        resolved = (ROOT / relative).resolve()
        if not resolved.is_relative_to(ROOT) or resolved.suffix.lower() not in {
            ".html", ".css", ".js", ".jpg", ".jpeg", ".png", ".webp", ".md"
        } or relative.startswith(("backend/", "models/")):
            return self.send_json(404, {"error": "Not found"})
        return super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path != "/api/infer":
            return self.send_json(404, {"error": "Unknown endpoint"})
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.send_json(403, {"error": "Same-origin requests only"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 250000:
                raise ValueError("Request must be between 1 and 250000 bytes")
            payload = json.loads(self.rfile.read(length))
            records = payload.get("records", [])
            provider = payload.get("provider")
            if not isinstance(records, list) or not 1 <= len(records) <= 100:
                raise ValueError("Choose between 1 and 100 records")
            if provider == "qwen_raw":
                domain = payload.get("domain")
                if domain not in DATA:
                    raise ValueError("Unknown domain")
                sanitized = []
                for row in records:
                    if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in ("id", "text", "target", "image")):
                        raise ValueError("Raw inference requires id, text, target and image strings")
                    if not row["target"].strip() or len(row["target"]) > 200 or not row["text"].strip() or len(row["text"]) > 12000:
                        raise ValueError("Provide a target (1–200 characters) and text (1–12000 characters)")
                    if not row["image"] or len(row["image"]) > 3000:
                        raise ValueError("Provide an image URL or bundled asset")
                    sanitized.append({k: row[k] for k in ("id", "text", "target", "image")})
                if len({r["id"] for r in sanitized}) != len(sanitized):
                    raise ValueError("Duplicate record IDs")
                with ENGINE_LOCK:
                    reply = get_raw().infer(sanitized, domain)
                return self.send_json(200, reply)
            selected = []
            for request in records:
                row = SOCIAL.get(request.get("id"))
                if not row or request.get("text") != row["text"] or (provider != "dasco_live" and request.get("target") != row["target"]):
                    raise ValueError("This target/text has no prepared features. Full image inference requires the missing backbone and preprocessing assets.")
                target = request.get("target")
                if not isinstance(target, str) or not 0 < len(target) <= 200:
                    raise ValueError("Invalid target")
                selected.append({**row, "target": target})
            if len({row["id"] for row in selected}) != len(selected):
                raise ValueError("Duplicate record IDs")
            if provider == "dasco":
                results = [{
                    "id": row["id"],
                    "result": row["history"],
                    "error": None if row["history"] else "No recorded model output for this target"
                } for row in selected]
                return self.send_json(200, {"results": results, "elapsed_ms": None})
            if provider not in {"qwen", "dasco_live"}:
                raise ValueError("Unknown model")
            with ENGINE_LOCK:
                if provider == "dasco_live":
                    predictions, elapsed = get_dasco().infer([row["id"] for row in selected], [row["target"] for row in selected])
                else:
                    predictions, elapsed = get_engine().infer([row["index"] for row in selected])
            return self.send_json(200, {
                "results": [{"id": row["id"], "result": result} for row, result in zip(selected, predictions)],
                "elapsed_ms": elapsed,
            })
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            return self.send_json(422, {"error": str(error)})
        except (ImportError, FileNotFoundError) as error:
            return self.send_json(503, {"error": "Feature engine unavailable. Install torch and restore models/. " + str(error)})
        except Exception as error:
            print("Inference failure:", repr(error), flush=True)
            return self.send_json(500, {"error": "Inference failed; inspect the server log"})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"GRC demo serving http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
