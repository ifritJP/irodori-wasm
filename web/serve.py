#!/usr/bin/env python3
"""COOP/COEP ヘッダ付きローカル開発・プレビュー配信サーバー（HTTP / HTTPS 対応）."""

import argparse
import logging
import ssl
import sys
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 1024 * 1024  # 1 MiB


class IrodoriWebHandler(SimpleHTTPRequestHandler):
    serve_dir: Path = BASE_DIR / "dist"
    wasm_dir: Path = BASE_DIR / "build-web"
    mf_model_path: Path | None = None
    small_model_path: Path | None = None
    pdd2_model_path: Path | None = None
    llm_model_path: Path | None = None
    llm_qwen_model_path: Path | None = None
    logger: logging.Logger = logging.getLogger("irodori_web_server")

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        if urlparse(self.path).path.endswith("/engine.html"):
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        self.logger.info("%s - %s", self.address_string(), format % args)

    def _resolve_file(self, url_path: str) -> Path | None:
        path = unquote(urlparse(url_path).path)
        if path in ("/", ""):
            return self.serve_dir / "index.html"
        if path == "/models/irodori-v5-mf-q8.gguf":
            return self.mf_model_path
        if path == "/models/irodori-v5-small-q8.gguf":
            return self.small_model_path
        if path == "/models/irodori-v5-pdd2-q8.gguf":
            return self.pdd2_model_path
        if path == "/models/LFM3-1.7B-QAD-Q4_0.gguf":
            return self.llm_model_path
        if path == "/models/Qwen3.5-2B-Q4_0.gguf":
            return self.llm_qwen_model_path
        if path.startswith("/wasm/"):
            rel = path[len("/wasm/"):]
            for root in (self.serve_dir / "wasm", self.wasm_dir):
                candidate = (root / rel).resolve()
                if str(candidate).startswith(str(root.resolve())) and candidate.is_file():
                    return candidate
            return None
        rel = path.lstrip("/")
        candidate = (self.serve_dir / rel).resolve()
        if str(candidate).startswith(str(self.serve_dir.resolve())) and candidate.is_file():
            return candidate
        if rel in ("LICENSE", "NOTICE.txt") and (BASE_DIR / rel).is_file():
            return BASE_DIR / rel
        return None

    def _guess_mime(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()
        return {
            ".html": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".mjs": "application/javascript; charset=utf-8",
            ".wasm": "application/wasm",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".txt": "text/plain; charset=utf-8",
            ".gguf": "application/octet-stream",
            ".wav": "audio/wav",
        }.get(ext, "application/octet-stream")

    def _serve_file(self, send_body: bool) -> None:
        try:
            target = self._resolve_file(self.path)
            if target is None or not target.is_file():
                self.send_error(404, "File not found")
                return
            size = target.stat().st_size
            parsed = urlparse(self.path)
            self.send_response(200)
            self.send_header("Content-Type", self._guess_mime(target))
            self.send_header("Content-Length", str(size))
            if "download=1" in (parsed.query or ""):
                dl_name = Path(unquote(parsed.path)).name or target.name
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
            self.end_headers()
            if not send_body:
                return
            with open(target, "rb") as f:
                while True:
                    chunk = f.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            self.logger.info("Client disconnected during transfer: %s", self.path)
        except Exception:
            self.logger.error("Error serving %s:\n%s", self.path, traceback.format_exc())
            print(f"[ERROR] Failed to serve {self.path}", file=sys.stderr)
            raise

    def do_HEAD(self) -> None:
        self._serve_file(send_body=False)

    def do_GET(self) -> None:
        self._serve_file(send_body=True)


class IrodoriHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64
    allow_reuse_address = True
    tls_context: ssl.SSLContext | None = None

    def process_request_thread(self, request, client_address) -> None:
        if self.tls_context is not None:
            try:
                request = self.tls_context.wrap_socket(request, server_side=True)
            except OSError as exc:
                IrodoriWebHandler.logger.warning("TLS handshake failed from %s: %s", client_address, exc)
                self.shutdown_request(request)
                return
        super().process_request_thread(request, client_address)


def main() -> int:
    parser = argparse.ArgumentParser(description="COOP/COEP static server for irodori-wasm")
    parser.add_argument("--dir", default="dist", help="Directory to serve (default: dist)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-mf", default=None, help="Optional local MF GGUF path (for web/ local mode)")
    parser.add_argument("--model-small", default=None, help="Optional local Small GGUF path (for web/ local mode)")
    parser.add_argument("--model-pdd2", default=None, help="Optional local PDD-2step GGUF path (sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF, local mode)")
    parser.add_argument("--model-llm", default=None, help="Optional local LFM3-1.7B-QAD-Q4_0 GGUF path (summary LLM, local mode)")
    parser.add_argument("--model-llm-qwen", default=None, help="Optional local Qwen3.5-2B-Q4_0 GGUF path (summary LLM, local mode)")
    parser.add_argument("--cert", default=None, help="TLS cert PEM path (enables HTTPS)")
    parser.add_argument("--key", default=None, help="TLS key PEM path (enables HTTPS)")
    parser.add_argument("--log", default="serve.log", help="Log file path")
    args = parser.parse_args()

    serve_dir = (BASE_DIR / args.dir).resolve()
    if not serve_dir.is_dir():
        print(f"[ERROR] Directory not found: {serve_dir}", file=sys.stderr)
        return 1

    logger = logging.getLogger("irodori_web_server")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(args.log, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    IrodoriWebHandler.serve_dir = serve_dir
    IrodoriWebHandler.mf_model_path = Path(args.model_mf).resolve() if args.model_mf else None
    IrodoriWebHandler.small_model_path = Path(args.model_small).resolve() if args.model_small else None
    IrodoriWebHandler.pdd2_model_path = Path(args.model_pdd2).resolve() if args.model_pdd2 else None
    IrodoriWebHandler.llm_model_path = Path(args.model_llm).resolve() if args.model_llm else None
    IrodoriWebHandler.llm_qwen_model_path = Path(args.model_llm_qwen).resolve() if args.model_llm_qwen else None
    IrodoriWebHandler.logger = logger

    scheme = "https" if (args.cert and args.key) else "http"
    server = IrodoriHTTPServer((args.host, args.port), IrodoriWebHandler)
    if args.cert and args.key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=args.cert, keyfile=args.key)
        server.tls_context = ctx

    print(f"irodori-wasm server listening on {scheme}://{args.host}:{args.port} (dir: {serve_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
