# irodori-cpu の WASM 版。emcmake cmake -B build-wasm && cmake --build build-wasm -j
cmake_minimum_required(VERSION 3.20)
project(irodori-wasm VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
option(IRODORI_WASM_SIMD "Build the WASM SIMD128 kernels" ON)
option(IRODORI_BUILD_WEB "Build browser WASM module (irodori_web)" OFF)

set(SIMD_FLAGS "")
if(IRODORI_WASM_SIMD)
    set(SIMD_FLAGS -msimd128 -mrelaxed-simd)
endif()
set(COMMON_FLAGS -pthread ${SIMD_FLAGS})
if(IRODORI_BUILD_WEB)
    list(APPEND COMMON_FLAGS -fwasm-exceptions)
endif()

add_library(irodori STATIC
    src/gguf.cpp src/codec.cpp src/dit.cpp src/linear.cpp src/speaker.cpp src/duration.cpp src/unicode.cpp
    src/text-normalizer.cpp src/tokenizer.cpp src/text-encoder.cpp src/sampler.cpp src/options.cpp src/synthesizer.cpp
    src/json.cpp src/stages.cpp src/wav.cpp src/resample.cpp src/loudness.cpp src/encoder.cpp src/voice-file.cpp
    src/parallel.cpp src/kernels/dispatch.cpp src/kernels/plain.cpp
    src/codec-conv.cpp src/sentences.cpp src/speaking.cpp src/cores.cpp src/pages.cpp src/kernels/plain-upsample.cpp
)
if(IRODORI_WASM_SIMD)
    target_sources(irodori PRIVATE src/kernels/wasm.cpp)
    target_compile_definitions(irodori PRIVATE IRODORI_WASM_SIMD=1)
endif()
target_include_directories(irodori PUBLIC src)
target_compile_options(irodori PRIVATE ${COMMON_FLAGS} -O3)

# Node 用の計測入口 (NODERAWFS でホストのファイルを直接読む)
add_executable(bench wasm/bench.cpp)
target_compile_options(bench PRIVATE ${COMMON_FLAGS} -O3)
target_link_libraries(bench PRIVATE irodori)
target_link_options(bench PRIVATE ${COMMON_FLAGS} -O3 -sNODERAWFS=1 -sPROXY_TO_PTHREAD -sALLOW_MEMORY_GROWTH=1
    -sMAXIMUM_MEMORY=4GB -sINITIAL_MEMORY=256MB -sSTACK_SIZE=8MB -sDEFAULT_PTHREAD_STACK_SIZE=4MB
    -sPTHREAD_POOL_SIZE=32 -sEXIT_RUNTIME=1)

if(IRODORI_BUILD_WEB)
    # ブラウザ Worker 用モジュール (NODERAWFS なし、固定メモリで pthreads 性能低下と 4GB 超過を防止)
    add_executable(irodori_web wasm/web_api.cpp)
    target_compile_options(irodori_web PRIVATE ${COMMON_FLAGS} -O3)
    target_link_libraries(irodori_web PRIVATE irodori)
    target_link_options(irodori_web PRIVATE ${COMMON_FLAGS} -O3
        -sMODULARIZE=1
        -sEXPORT_NAME=createIrodoriModule
        -sENVIRONMENT=web,worker
        -sFORCE_FILESYSTEM=1
        -sALLOW_MEMORY_GROWTH=0
        -sINITIAL_MEMORY=3774873600
        -sSTACK_SIZE=4MB
        -sDEFAULT_PTHREAD_STACK_SIZE=2MB
        -sPTHREAD_POOL_SIZE=12
        -sNO_EXIT_RUNTIME=1
        "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap','UTF8ToString','FS','HEAPU8','HEAPF32']"
    )
endif()
