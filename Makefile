DOCKER_OUT ?= out
SERVE_HOST ?= localhost

.DEFAULT_GOAL := help

.PHONY: help build-web build-node dist serve serve-https gen-cert clean docker-build docker-verify

CERT_DIR ?= web/certs
CERT_HOST ?=
CERT_DAYS ?= 365
SERVE_PORT ?= 8765

help: ## このヘルプを表示 (既定ターゲット)
	@echo "使い方: make <ターゲット>"
	@echo ""
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "変数: DOCKER_OUT=$(DOCKER_OUT)  SERVE_DIR=$(SERVE_DIR)  CMAKE=$(CMAKE)"

# emsdk の PATH に emscripten/cmake ディレクトリが含まれる環境では make が誤実行するためフルパス指定可能に
CMAKE ?= cmake

build-web: ## Web 向け wasm をビルド (要 emsdk)
	emcmake $(CMAKE) -B build-web -DIRODORI_WASM_SIMD=ON -DIRODORI_BUILD_WEB=ON
	$(CMAKE) --build build-web --target irodori_web -j

build-node: ## Node 向けベンチをビルド (要 emsdk)
	emcmake $(CMAKE) -B build-simd -DIRODORI_WASM_SIMD=ON
	$(CMAKE) --build build-simd --target bench -j

# 内部用（Docker 内で実行）: ホストで直接使う場合は emsdk を有効にしてから
dist: build-web ## dist/ を生成 (Docker 内用 / 要 emsdk)
	python3 web/build_dist.py

# 配信ディレクトリ: Docker ビルドの出力 (make docker-build → out/dist)
SERVE_DIR ?= $(DOCKER_OUT)/dist

serve: ## out/dist を http://127.0.0.1:8765/ で配信
	@echo "配信ディレクトリ: $(SERVE_DIR)  (http://$(SERVE_HOST):$(SERVE_PORT)/ , 拡張用エンジン: http://$(SERVE_HOST):$(SERVE_PORT)/engine.html)"
	@test -f $(SERVE_DIR)/engine.html || { echo "[ERROR] $(SERVE_DIR)/engine.html がありません。先に make docker-build を実行してください" >&2; exit 1; }
	python3 web/serve.py --dir $(SERVE_DIR) --host $(SERVE_HOST) --port $(SERVE_PORT)

gen-cert: ## HTTPS 開発用の自己署名証明書と秘密鍵を $(CERT_DIR)/ に生成 (CERT_HOST=192.168.x.x で指定可)
	@mkdir -p $(CERT_DIR)
	@HOST_VAL="$(CERT_HOST)"; \
	if [ -z "$$HOST_VAL" ]; then HOST_VAL=$$(hostname -I 2>/dev/null | awk '{print $$1}'); fi; \
	SAN="DNS:localhost,IP:127.0.0.1"; \
	if [ -n "$$HOST_VAL" ] && [ "$$HOST_VAL" != "127.0.0.1" ] && [ "$$HOST_VAL" != "localhost" ]; then \
		if echo "$$HOST_VAL" | grep -Eq '^[0-9]+(\.[0-9]+){3}$$'; then SAN="$$SAN,IP:$$HOST_VAL"; else SAN="$$SAN,DNS:$$HOST_VAL"; fi; \
	fi; \
	echo "SAN: $$SAN"; \
	openssl req -x509 -newkey rsa:2048 -nodes \
		-keyout "$(CERT_DIR)/key.pem" -out "$(CERT_DIR)/cert.pem" \
		-days "$(CERT_DAYS)" -subj "/CN=irodori-local" \
		-addext "subjectAltName=$$SAN" 2>/dev/null; \
	chmod 600 "$(CERT_DIR)/key.pem"; \
	echo "生成完了: $(CERT_DIR)/cert.pem , $(CERT_DIR)/key.pem"

serve-https: ## out/dist を HTTPS で配信 ($(CERT_DIR)/{cert,key}.pem を使用。無ければ先に make gen-cert)
	@test -f $(SERVE_DIR)/engine.html || { echo "[ERROR] $(SERVE_DIR)/engine.html がありません。先に make docker-build を実行してください" >&2; exit 1; }
	@test -f $(CERT_DIR)/cert.pem && test -f $(CERT_DIR)/key.pem || { echo "[ERROR] $(CERT_DIR)/{cert,key}.pem がありません。先に make gen-cert を実行してください" >&2; exit 1; }
	@echo "HTTPS 配信: https://$(SERVE_HOST):$(SERVE_PORT)/engine.html (cert=$(CERT_DIR)/cert.pem)"
	python3 web/serve.py --dir $(SERVE_DIR) --host $(SERVE_HOST) --port $(SERVE_PORT) --cert $(CERT_DIR)/cert.pem --key $(CERT_DIR)/key.pem

# --- Docker 再現ビルド (ホストに emsdk 不要) ---
# 成果物: $(DOCKER_OUT)/wasm/irodori_web.{js,wasm}, dist/, SHA256SUMS, BUILD_INFO.txt

docker-build: ## Docker で再現ビルド (成果物: out/)
	rm -rf $(DOCKER_OUT)
	docker build -f docker/Dockerfile --target artifact --output type=local,dest=$(DOCKER_OUT) .
	@echo "--- $(DOCKER_OUT)/SHA256SUMS ---"; grep wasm/ $(DOCKER_OUT)/SHA256SUMS

# キャッシュなしで 2 回目をビルドし、SHA256SUMS がバイト一致するか検証
docker-verify: docker-build ## キャッシュなし再ビルドでバイト一致を検証
	rm -rf $(DOCKER_OUT)-verify
	docker build --no-cache -f docker/Dockerfile --target artifact --output type=local,dest=$(DOCKER_OUT)-verify .
	diff $(DOCKER_OUT)/SHA256SUMS $(DOCKER_OUT)-verify/SHA256SUMS
	rm -rf $(DOCKER_OUT)-verify
	@echo "OK: 再ビルド結果がバイト一致しました"

clean: ## ビルド成果物を削除
	rm -rf build-web build-simd dist out out-verify


push_gh-pages:
# 2. gh-pages を別のフォルダ（worktree）に取り出す
	git worktree add ../irodori-gh-pages gh-pages
# 3. dist の中身で置き換える（.git は残し、dist にないファイルは消す）
	rsync -a --delete --exclude .git out/dist/ ../irodori-gh-pages/
# 4. コミットして push
	(cd ../irodori-gh-pages;		\
		git add -A;			\
		git commit -m "Deploy dist from main ($(git -C ../irodori-wasm-repo rev-parse --short main))";	\
		git push origin gh-pages)
# 5. 後片付け
	git worktree remove ../irodori-gh-pages
