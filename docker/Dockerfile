# irodori-wasm 再現ビルド用 Dockerfile
#
#   docker build -f docker/Dockerfile --output type=local,dest=out .
#   (通常は `make docker-build` を使用)
#
# - Emscripten のバージョンとイメージ内容を digest で固定し、誰がビルドしても
#   同一の irodori_web.js / irodori_web.wasm（バイト一致）になることを目的とする。
# - Firefox 拡張 (AMO) 提出時のソース再現手順としてそのまま使える。
# - EMSDK_IMAGE を差し替える場合は README の「Docker ビルド」節を参照。

ARG EMSDK_IMAGE=emscripten/emsdk:7.0.5@sha256:b65cf3fb6a6737d45401458342164e1e5a1f20b5917bc4dc6c445bae6a0f10c1

# ---- LLM (LFM3 / llama.cpp) のブラウザ用モジュール lfm_web ----
# llama.cpp は固定コミットを取得し、llm/patches のパッチを当ててビルドする
FROM ${EMSDK_IMAGE} AS llm
ARG LLAMA_CPP_COMMIT=a10292098171621ff1daae85e880f6db0c0aeea4
ENV LC_ALL=C.UTF-8 \
    TZ=UTC \
    SOURCE_DATE_EPOCH=0
WORKDIR /llama.cpp
RUN git init -q \
 && git remote add origin https://github.com/ggml-org/llama.cpp.git \
 && git fetch -q --depth 1 origin ${LLAMA_CPP_COMMIT} \
 && git -c advice.detachedHead=false checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "${LLAMA_CPP_COMMIT}"
COPY llm /src/llm
RUN git apply /src/llm/patches/llama.cpp-wasm.patch \
 && emcmake cmake -S /src/llm -B /build-llm -DLLAMA_DIR=/llama.cpp -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm32 >/dev/null \
 && cmake --build /build-llm --target lfm_web -j \
 && emcmake cmake -S /src/llm -B /build-llm-gpu -DLLAMA_DIR=/llama.cpp -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm32 -DLFM_WEBGPU=ON >/dev/null \
 && cmake --build /build-llm-gpu --target lfm_web_gpu -j \
 && ls -la /build-llm/lfm_web.* /build-llm-gpu/lfm_web_gpu.*

# ---- irodori (TTS) 本体・Web 一式・拡張 ----
FROM ${EMSDK_IMAGE} AS build
ARG EMSDK_IMAGE
ARG LLAMA_CPP_COMMIT=a10292098171621ff1daae85e880f6db0c0aeea4
# 出力を環境に依存させないための固定値（ビルドパス・ロケール・時刻・並列数）
ENV LC_ALL=C.UTF-8 \
    TZ=UTC \
    SOURCE_DATE_EPOCH=0 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /src
COPY CMakeLists.txt Makefile LICENSE NOTICE.txt ./
COPY src ./src
COPY wasm ./wasm
COPY web ./web
COPY llm ./llm
COPY --from=llm /build-llm/lfm_web.js /build-llm/lfm_web.wasm /build-llm-gpu/lfm_web_gpu.js /build-llm-gpu/lfm_web_gpu.wasm ./build-llm/
RUN make dist CMAKE=$(command -v cmake) \
 && mkdir -p /out/wasm \
 && cp build-web/irodori_web.js build-web/irodori_web.wasm build-llm/lfm_web.js build-llm/lfm_web.wasm build-llm/lfm_web_gpu.js build-llm/lfm_web_gpu.wasm /out/wasm/ \
 && cp -a dist /out/dist \
 && cp LICENSE NOTICE.txt /out/ \
 && cd /out \
 && { echo "emcc:        $(emcc --version | head -1)"; \
      echo "image:       ${EMSDK_IMAGE}"; \
      echo "cmake:       $(cmake --version | head -1)"; \
      echo "llama.cpp:   ${LLAMA_CPP_COMMIT} + llm/patches/llama.cpp-wasm.patch"; \
      echo "source_hash: $(cd /src && find CMakeLists.txt Makefile src wasm web llm -type f ! -name '*.log' ! -path '*/__pycache__/*' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)"; \
    } > BUILD_INFO.txt \
 && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS \
 && cat BUILD_INFO.txt && grep wasm/ SHA256SUMS

# 成果物だけを取り出すステージ（--output type=local で out/ に展開される）
FROM scratch AS artifact
COPY --from=build /out/ /
