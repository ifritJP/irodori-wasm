.PHONY: build-web build-node dist serve clean

build-web:
	emcmake cmake -B build-web -DIRODORI_WASM_SIMD=ON -DIRODORI_BUILD_WEB=ON
	cmake --build build-web --target irodori_web -j

build-node:
	emcmake cmake -B build-simd -DIRODORI_WASM_SIMD=ON
	cmake --build build-simd --target bench -j

dist: build-web
	python3 web/build_dist.py

serve:
	python3 web/serve.py --dir dist --host 127.0.0.1 --port 8765

clean:
	rm -rf build-web build-simd dist
