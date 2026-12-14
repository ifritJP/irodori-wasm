.PHONY: build-web build-node dist serve clean docker-build docker-verify firefox-ext

# emsdk の PATH に emscripten/cmake ディレクトリが含まれる環境では make が誤実行するためフルパス指定可能に
CMAKE ?= cmake

build-web:
	emcmake $(CMAKE) -B build-web -DIRODORI_WASM_SIMD=ON -DIRODORI_BUILD_WEB=ON
	$(CMAKE) --build build-web --target irodori_web -j

build-node:
	emcmake $(CMAKE) -B build-simd -DIRODORI_WASM_SIMD=ON
	$(CMAKE) --build build-simd --target bench -j

dist: build-web
	python3 web/build_dist.py

serve:
	python3 web/serve.py --dir dist --host 127.0.0.1 --port 8765

# Firefox 拡張サンプルを zip 化 (out-ext/irodori-firefox-ext-<ver>.zip)
firefox-ext:
	python3 firefox-ext/build_ext.py out-ext

# --- Docker 再現ビルド (ホストに emsdk 不要) ---
# 成果物: $(DOCKER_OUT)/wasm/irodori_web.{js,wasm}, dist/, firefox-ext/*.zip, SHA256SUMS, BUILD_INFO.txt
DOCKER_OUT ?= out

docker-build:
	rm -rf $(DOCKER_OUT)
	docker build -f docker/Dockerfile --target artifact --output type=local,dest=$(DOCKER_OUT) .
	@echo "--- $(DOCKER_OUT)/SHA256SUMS ---"; grep wasm/ $(DOCKER_OUT)/SHA256SUMS

# キャッシュなしで 2 回目をビルドし、SHA256SUMS がバイト一致するか検証
docker-verify: docker-build
	rm -rf $(DOCKER_OUT)-verify
	docker build --no-cache -f docker/Dockerfile --target artifact --output type=local,dest=$(DOCKER_OUT)-verify .
	diff $(DOCKER_OUT)/SHA256SUMS $(DOCKER_OUT)-verify/SHA256SUMS
	rm -rf $(DOCKER_OUT)-verify
	@echo "OK: 再ビルド結果がバイト一致しました"

clean:
	rm -rf build-web build-simd dist out out-verify out-ext
