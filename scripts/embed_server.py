#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/embeddings server backed by FastEmbed.

This exists for offline, no-API-key benchmarks:

    pip install fastembed
    python scripts/embed_server.py --model BAAI/bge-small-zh-v1.5 --port 8010

Then point the Go CLI at it:

    agent kb ingest ... --embed openai \
      --embed-base-url http://127.0.0.1:8010/v1 \
      --embed-model BAAI/bge-small-zh-v1.5 --dim 512

FastEmbed downloads the ONNX model on first use. It is a real neural embedding
model, not the hash baseline; it is intentionally a smaller local model, not
bge-m3 or text-embedding-3-small.
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastembed import TextEmbedding

MODEL = None
MODEL_NAME = ""
DIM = 0


class Handler(BaseHTTPRequestHandler):
    server_version = "fastembed-openai/0.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/v1/health"):
            self._json(200, {"status": "ok", "model": MODEL_NAME, "dim": DIM})
        elif self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/embeddings":
            self._json(404, {"error": {"message": "not found"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            inputs = payload.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            if not inputs:
                raise ValueError("input is empty")
            vectors = list(MODEL.embed(inputs, batch_size=64))
            data = []
            for i, vec in enumerate(vectors):
                if len(vec) != DIM:
                    raise ValueError(f"dimension mismatch: {len(vec)} != {DIM}")
                data.append({"object": "embedding", "index": i, "embedding": vec.tolist()})
            self._json(200, {"object": "list", "model": MODEL_NAME, "data": data})
        except Exception as exc:  # keep the endpoint's error shape OpenAI-like
            self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})


def main():
    global MODEL, MODEL_NAME, DIM
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--cache-dir", default=".tmp/fastembed")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    MODEL_NAME = args.model
    MODEL = TextEmbedding(model_name=args.model, cache_dir=args.cache_dir)
    probe = list(MODEL.embed(["dimension probe"]))[0]
    DIM = len(probe)
    print(f"embedding server: {args.host}:{args.port} model={MODEL_NAME} dim={DIM}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
