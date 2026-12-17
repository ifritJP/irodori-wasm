# LFM3 (llama.cpp) の WASM 版（要約・ポッドキャスト原稿の生成用）。lfm3-wasm から取り込み。
#   emcmake cmake -S llm -B build-llm -DLLAMA_DIR=<パッチ適用済み llama.cpp> -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm32
#   cmake --build build-llm --target lfm_web -j
# 通常は docker/Dockerfile が llama.cpp を固定コミットで取得し、patches/ を当ててビルドする。
cmake_minimum_required(VERSION 3.20)
project(irodori-llm LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(LLAMA_DIR "" CACHE PATH "patches/llama.cpp-wasm.patch を適用した llama.cpp のソース")
if(NOT EXISTS "${LLAMA_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "LLAMA_DIR に llama.cpp のソースを指定してください: '${LLAMA_DIR}'")
endif()
# -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm32 が無いと ggml が WASM SIMD を使わない汎用実装になる
if(NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "wasm32")
    message(FATAL_ERROR "-DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm32 を指定してください (現在: ${CMAKE_SYSTEM_PROCESSOR})")
endif()

option(LFM_WEBGPU "Build WebGPU-enabled lfm_web_gpu target" OFF)
set(LLAMA_WASM_MEM64 OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_HTML OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
if(LFM_WEBGPU)
    set(GGML_WEBGPU ON CACHE BOOL "" FORCE)
    set(GGML_WEBGPU_JSPI ON CACHE BOOL "" FORCE)
    add_compile_options(-pthread -msimd128 -mrelaxed-simd -fwasm-exceptions)
    add_link_options(-pthread -fwasm-exceptions)
else()
    add_compile_options(-pthread -msimd128 -mrelaxed-simd)
    add_link_options(-pthread)
endif()

add_subdirectory(${LLAMA_DIR} llama.cpp EXCLUDE_FROM_ALL)

add_library(lfm_api STATIC wasm/lfm_api.cpp)
target_link_libraries(lfm_api PUBLIC llama)
target_include_directories(lfm_api PUBLIC wasm)
target_compile_options(lfm_api PRIVATE -O3)
if(LFM_WEBGPU)
    target_compile_definitions(lfm_api PRIVATE GGML_USE_WEBGPU=1)
endif()

# ブラウザ Worker 用。WORKERFS で OPFS の File を複製せずに読む。
if(LFM_WEBGPU)
    add_executable(lfm_web_gpu wasm/web_main.cpp)
    target_link_libraries(lfm_web_gpu PRIVATE lfm_api)
    target_link_options(lfm_web_gpu PRIVATE -O3
        -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sINITIAL_MEMORY=256MB
        -sSTACK_SIZE=8MB -sDEFAULT_PTHREAD_STACK_SIZE=2MB -sPTHREAD_POOL_SIZE=4
        -lworkerfs.js
        -sMODULARIZE=1
        -sEXPORT_NAME=createLfmGpuModule
        -sENVIRONMENT=web,worker
        -sFORCE_FILESYSTEM=1
        -sNO_EXIT_RUNTIME=1
        "-sEXPORTED_FUNCTIONS=['_main','_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap','UTF8ToString','stringToNewUTF8','FS','WORKERFS']"
        "-sJSPI_EXPORTS=['w_init','w_destroy','w_start','w_prefill_begin','w_prefill_step','w_prefill_abort','w_next']"
    )
else()
    add_executable(lfm_web wasm/web_main.cpp)
    target_link_libraries(lfm_web PRIVATE lfm_api)
    target_link_options(lfm_web PRIVATE -O3
        -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sINITIAL_MEMORY=512MB
        -sSTACK_SIZE=8MB -sDEFAULT_PTHREAD_STACK_SIZE=2MB -sPTHREAD_POOL_SIZE=16
        -lworkerfs.js
        -sMODULARIZE=1
        -sEXPORT_NAME=createLfmModule
        -sENVIRONMENT=web,worker
        -sFORCE_FILESYSTEM=1
        -sNO_EXIT_RUNTIME=1
        "-sEXPORTED_FUNCTIONS=['_main','_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap','UTF8ToString','stringToNewUTF8','FS','WORKERFS']"
    )
endif()
