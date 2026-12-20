#!/usr/bin/env python3
"""Cloudflare Pages 公開用静的ディレクトリ (dist/) 生成＆公開前監査スクリプト."""

import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
WASM_DIR = BASE_DIR / "build-web"
LLM_DIR = BASE_DIR / "build-llm"  # Docker の llm ステージの出力 (lfm_web.{js,wasm})
DIST_DIR = BASE_DIR / "dist"

HEADERS_CONTENT = """/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  Cross-Origin-Resource-Policy: same-origin

/engine.html
  Content-Security-Policy: frame-ancestors 'none'
  X-Frame-Options: DENY
"""

DIST_CONFIG_JS = """// 公開用設定（重みは Hugging Face からブラウザへ直接取得）
window.IRODORI_CONFIG = {
  source: "huggingface",
};
"""

FORBIDDEN_PATTERNS = [
    "192.168.",
    "127.0.0.1",
    "BEGIN PRIVATE KEY",
    "BEGIN RSA PRIVATE KEY",
    "BEGIN CERTIFICATE",
]


def audit_dist(dist_dir: Path) -> list[str]:
    issues: list[str] = []
    for p in sorted(dist_dir.rglob("*")):
        if not p.is_file():
            continue
        size = p.stat().st_size
        if size > 25 * 1024 * 1024:
            issues.append(f"25 MiB 上限超過: {p.relative_to(dist_dir)} ({size} bytes)")
        if p.suffix in {".pem", ".key", ".log", ".py"}:
            issues.append(f"公開不要ファイル混入: {p.relative_to(dist_dir)}")
        if p.suffix in {".html", ".js", ".txt", ".css", ""} and p.name != "irodori_web.wasm":
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN_PATTERNS:
                if pat in text:
                    issues.append(f"禁止文字列 '{pat}' を検出: {p.relative_to(dist_dir)}")
    return issues


def main() -> int:
    required = [
        WEB_DIR / "index.html",
        WEB_DIR / "app.js",
        WEB_DIR / "worker.js",
        WEB_DIR / "codec-webgpu.js",
        WEB_DIR / "coi-sw.js",
        WEB_DIR / "irodori-common.js",
        WEB_DIR / "engine.html",
        WEB_DIR / "engine.js",
        WEB_DIR / "llm-worker.js",
        WEB_DIR / "engine-llm.js",
        WEB_DIR / "chibi-worker.js",
        WEB_DIR / "vendor" / "chibi-runtime" / "LICENSE",
        WASM_DIR / "irodori_web.js",
        WASM_DIR / "irodori_web.wasm",
        BASE_DIR / "LICENSE",
        BASE_DIR / "NOTICE.txt",
    ]
    for p in required:
        if not p.is_file():
            print(f"[ERROR] 必須ファイルが見つかりません: {p}", file=sys.stderr)
            return 1

    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    (DIST_DIR / "wasm").mkdir(parents=True, exist_ok=True)

    shutil.copy2(WEB_DIR / "index.html", DIST_DIR / "index.html")
    shutil.copy2(WEB_DIR / "app.js", DIST_DIR / "app.js")
    shutil.copy2(WEB_DIR / "worker.js", DIST_DIR / "worker.js")
    shutil.copy2(WEB_DIR / "coi-sw.js", DIST_DIR / "coi-sw.js")
    for name in ("irodori-common.js", "codec-webgpu.js", "engine.html", "engine.js", "engine-llm.js", "llm-worker.js", "chibi-worker.js"):
        shutil.copy2(WEB_DIR / name, DIST_DIR / name)
    # chibi-tts の軽量 TTS（chibi-runtime 0.1.0 の npm 配布物を無改変で同梱。tts / yomi のみ）
    shutil.copytree(WEB_DIR / "vendor" / "chibi-runtime", DIST_DIR / "vendor" / "chibi-runtime")
    # 要約・ポッドキャスト用 LLM（無い場合はその機能だけ無効になる）
    if (LLM_DIR / "lfm_web.wasm").is_file():
        shutil.copy2(LLM_DIR / "lfm_web.js", DIST_DIR / "wasm" / "lfm_web.js")
        shutil.copy2(LLM_DIR / "lfm_web.wasm", DIST_DIR / "wasm" / "lfm_web.wasm")
    else:
        print(f"[WARN] {LLM_DIR}/lfm_web.wasm がありません。要約ポッドキャスト機能は使えません", file=sys.stderr)
    if (LLM_DIR / "lfm_web_gpu.wasm").is_file():
        shutil.copy2(LLM_DIR / "lfm_web_gpu.js", DIST_DIR / "wasm" / "lfm_web_gpu.js")
        shutil.copy2(LLM_DIR / "lfm_web_gpu.wasm", DIST_DIR / "wasm" / "lfm_web_gpu.wasm")
    shutil.copy2(WASM_DIR / "irodori_web.js", DIST_DIR / "wasm" / "irodori_web.js")
    shutil.copy2(WASM_DIR / "irodori_web.wasm", DIST_DIR / "wasm" / "irodori_web.wasm")
    shutil.copy2(BASE_DIR / "LICENSE", DIST_DIR / "LICENSE")
    shutil.copy2(BASE_DIR / "NOTICE.txt", DIST_DIR / "NOTICE.txt")

    (DIST_DIR / "config.js").write_text(DIST_CONFIG_JS, encoding="utf-8")
    (DIST_DIR / "_headers").write_text(HEADERS_CONTENT, encoding="utf-8")
    (DIST_DIR / ".nojekyll").write_text("", encoding="utf-8")

    issues = audit_dist(DIST_DIR)
    if issues:
        print("[ERROR] 公開前監査で問題を検出しました:", file=sys.stderr)
        for item in issues:
            print("  -", item, file=sys.stderr)
        return 1

    total_bytes = 0
    print(f"dist/ 生成・公開前監査 OK: {DIST_DIR}")
    for p in sorted(DIST_DIR.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            print(f"  {p.relative_to(DIST_DIR)}  ({sz / 1024:.1f} KiB)")
    print(f"合計サイズ: {total_bytes / 1024:.1f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
