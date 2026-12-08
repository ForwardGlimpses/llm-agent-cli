#!/usr/bin/env python3
"""OpenAI-compatible /v1/embeddings server for a local BGE-M3 ONNX export.

The ModelScope BAAI/bge-m3 repository ships an ONNX graph with external
weights (`model.onnx` + `model.onnx_data`) and a fast tokenizer. This script
avoids PyTorch entirely:

    onnxruntime + tokenizers + numpy

BGE-M3 uses CLS pooling (see 1_Pooling/config.json) and L2-normalised vectors.

    python scripts/embed_server_onnx.py --model-dir .tmp/bge-m3 --port 8013
    agent kb ingest ... --embed openai \
      --embed-base-url http://127.0.0.1:8013/v1 \
      --embed-model BAAI/bge-m3 --dim 1024
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SESSION = None
TOKENIZER = None
INPUT_NAMES = set()
OUTPUT_NAME = ""
MODEL_NAME = "BAAI/bge-m3"
DIM = 0


def load(model_dir: str):
    global SESSION, TOKENIZER, INPUT_NAMES, OUTPUT_NAME, DIM
    model_path = os.path.join(model_dir, "model.onnx")
    tokenizer_path = os.path.join(model_dir, "tokenizer.json")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(16, os.cpu_count() or 8))
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    SESSION = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    INPUT_NAMES = {i.name for i in SESSION.get_inputs()}
    OUTPUT_NAME = SESSION.get_outputs()[0].name
    TOKENIZER = Tokenizer.from_file(tokenizer_path)
    TOKENIZER.enable_truncation(max_length=8192)
    TOKENIZER.enable_padding(pad_id=1, pad_token="<pad>")
    probe = embed(["dimension probe"])
    DIM = int(probe.shape[1])
    print(f"bge-m3 onnx: model_dir={model_dir} dim={DIM} inputs={sorted(INPUT_NAMES)} output={OUTPUT_NAME}", flush=True)


def embed(texts):
    encodings = TOKENIZER.encode_batch(texts)
    input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
    attention = np.array([e.attention_mask for e in encodings], dtype=np.int64)
    feed = {"input_ids": input_ids, "attention_mask": attention}
    if "token_type_ids" in INPUT_NAMES:
        feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
    outputs = SESSION.run([OUTPUT_NAME], feed)
    hidden = outputs[0]
    # last_hidden_state: [batch, seq, 1024] -> CLS token.
    vecs = hidden[:, 0, :] if hidden.ndim == 3 else hidden
    vecs = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


class Handler(BaseHTTPRequestHandler):
    server_version = "bge-m3-onnx/0.1"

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
        path = self.path.rstrip("/")
        if path in ("/health", "/v1/health"):
            self._json(200, {"status": "ok", "model": MODEL_NAME, "dim": DIM})
        elif path == "/v1/models":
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
            vectors = embed(inputs)
            data = [
                {"object": "embedding", "index": i, "embedding": vec.tolist()}
                for i, vec in enumerate(vectors)
            ]
            self._json(200, {"object": "list", "model": MODEL_NAME, "data": data})
        except Exception as exc:
            self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=".tmp/bge-m3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8013)
    args = parser.parse_args()
    load(args.model_dir)
    print(f"embedding server: {args.host}:{args.port} model={MODEL_NAME} dim={DIM}", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
