#!/usr/bin/env python3
"""Optional local Mem0 OSS HTTP server wrapping ``mem0.Memory.from_config``.

Routes all Mem0 LLM and embedding traffic through MemROI's loopback
``ServiceMeteringProxy`` so memory-side usage is metered independently.
Never imported by ``harness/`` or ``adapters/``.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mem0 import Memory


def _force_proxy_env(proxy_url: str) -> None:
    """Prevent mem0's OpenAILLM from bypassing ServiceMeteringProxy via env keys."""
    for key in ("OPENROUTER_API_KEY", "OPENROUTER_API_BASE", "OPENAI_API_KEY"):
        os.environ.pop(key, None)
    os.environ["OPENAI_BASE_URL"] = proxy_url.rstrip("/")
    os.environ["OPENAI_API_KEY"] = "loopback-metered"


def build_memory(
    *,
    proxy_url: str,
    llm_model: str,
    embed_model: str,
    embed_dims: int,
    data_dir: Path,
) -> Memory:
    _force_proxy_env(proxy_url)
    data_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "version": "v1.1",
        "llm": {
            "provider": "openai",
            "config": {
                "model": llm_model,
                "api_key": "loopback-metered",
                "openai_base_url": proxy_url.rstrip("/"),
                "temperature": 0.0,
                "max_tokens": 2048,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": embed_model,
                "api_key": "loopback-metered",
                "openai_base_url": proxy_url.rstrip("/"),
                "embedding_dims": embed_dims,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "memroi",
                "path": str(data_dir / "qdrant"),
                "embedding_model_dims": embed_dims,
            },
        },
        "history_db_path": str(data_dir / "history.db"),
    }
    return Memory.from_config(config)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--proxy-url", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--embed-model", required=True)
    parser.add_argument("--embed-dims", type=int, default=1536)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    _force_proxy_env(args.proxy_url)

    memory = build_memory(
        proxy_url=args.proxy_url,
        llm_model=args.llm_model,
        embed_model=args.embed_model,
        embed_dims=args.embed_dims,
        data_dir=args.data_dir,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _send_json(self, status: int, payload: Any) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            if self.path in {"/health", "/openapi.json"}:
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                if self.path == "/memories":
                    res = memory.add(
                        body["messages"],
                        user_id=body.get("user_id"),
                    )
                    self._send_json(200, res if isinstance(res, dict) else {"results": res})
                    return
                if self.path == "/search":
                    filters = body.get("filters")
                    if filters is None and body.get("user_id"):
                        filters = {"user_id": body["user_id"]}
                    res = memory.search(
                        body["query"],
                        top_k=int(body.get("top_k", 8)),
                        filters=filters,
                    )
                    rows = (
                        res.get("results", [])
                        if isinstance(res, dict)
                        else (res if isinstance(res, list) else [])
                    )
                    self._send_json(200, {"results": rows})
                    return
                self._send_json(404, {"error": "not_found"})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": type(exc).__name__, "detail": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        json.dumps({"listen": f"http://127.0.0.1:{server.server_address[1]}"}),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
