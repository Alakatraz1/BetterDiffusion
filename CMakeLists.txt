cmake_minimum_required(VERSION 3.24)

# Configure Multi-Arch NVIDIA GPU Targets (Turing sm_75, Ampere sm_86, Ada sm_89, Blackwell sm_120)
# prior to project() so CMake's CUDA compiler detection uses valid architectures.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  find_program(BD_NVCC_EXE nvcc PATHS /usr/local/cuda/bin ENV PATH)
  if(BD_NVCC_EXE)
    execute_process(
      COMMAND "${BD_NVCC_EXE}" --version
      OUTPUT_VARIABLE BD_NVCC_VER_OUT
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(BD_NVCC_VER_OUT MATCHES "release ([0-9]+\\.[0-9]+)")
      set(BD_DETECTED_CUDA_VER "${CMAKE_MATCH_1}")
    endif()
  endif()
  if(DEFINED BD_DETECTED_CUDA_VER AND BD_DETECTED_CUDA_VER VERSION_GREATER_EQUAL "12.8")
    set(CMAKE_CUDA_ARCHITECTURES "75-real;86-real;89-real;120-real;120-virtual")
  else()
    # CUDA < 12.8: native SASS for 75/86/89 + PTX virtual 89 for Blackwell sm_120 JIT forward-compat
    set(CMAKE_CUDA_ARCHITECTURES "75-real;86-real;89-real;89-virtual")
  endif()
  if(DEFINED BD_DETECTED_CUDA_VER AND BD_DETECTED_CUDA_VER VERSION_LESS "12.4")
    find_program(BD_GXX12 g++-12)
    find_program(BD_CLANGXX NAMES clang++-18 clang++)
    if(BD_GXX12 AND NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
      set(CMAKE_CUDA_HOST_COMPILER "${BD_GXX12}")
    elseif(BD_CLANGXX AND NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
      set(CMAKE_CUDA_HOST_COMPILER "${BD_CLANGXX}")
      file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
      set(BD_CUDAFE_COMPAT "${CMAKE_CURRENT_BINARY_DIR}/generated/cudafe_compat.h")
      file(WRITE "${BD_CUDAFE_COMPAT}"
           "#define __reference_constructs_from_temporary(a, b) false\n"
           "#define __reference_converts_from_temporary(a, b) false\n")
      string(APPEND CMAKE_CUDA_FLAGS_INIT
             " -allow-unsupported-compiler -Xcudafe=--preinclude=${BD_CUDAFE_COMPAT}")
      if(EXISTS "/usr/lib/gcc/x86_64-linux-gnu/13")
        string(APPEND CMAKE_CUDA_FLAGS_INIT
               " -Xcompiler=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13")
      endif()
    else()
      string(APPEND CMAKE_CUDA_FLAGS_INIT " -allow-unsupported-compiler")
    endif()
  endif()
endif()

project(
  betterdiff
  VERSION 1.0.0
  DESCRIPTION "Hardware-Native C++20/CUDA Diffusion Inference Engine & Zero-Bloat Studio"
  LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# nvcc < 12.4 cannot parse libstdc++-13 C++20 headers (<format>, <span>) in device TUs;
# host .cpp sources remain strict C++20 regardless.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.4")
  set(CMAKE_CUDA_STANDARD 17)
else()
  set(CMAKE_CUDA_STANDARD 20)
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(BETTERDIFF_BUILD_TESTS "Build BetterDiffusion CTest unit test suite" ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ============================================================================
# Embed include/betterdiff/web/index.html directly into C++ header at build time
# ============================================================================
set(BD_WEB_HTML "${CMAKE_CURRENT_SOURCE_DIR}/include/betterdiff/web/index.html")
set(BD_CLIP_ZLIB "${CMAKE_CURRENT_SOURCE_DIR}/assets/clip_bpe_embedded.zlib")
set(BD_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(BD_EMBED_HDR "${BD_GEN_DIR}/embedded_web_ui.hpp")
set(BD_CLIP_HDR "${BD_GEN_DIR}/embedded_clip_bpe.hpp")
set(BD_EMBED_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/embed_web_ui.cmake")
set(BD_EMBED_CLIP_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/embed_clip_bpe.cmake")

file(MAKE_DIRECTORY "${BD_GEN_DIR}")
file(
  WRITE "${BD_EMBED_SCRIPT}"
  [=[
file(READ "${INPUT_FILE}" HEX_CONTENT HEX)
string(LENGTH "${HEX_CONTENT}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTE_LIST "${HEX_CONTENT}")
file(WRITE "${OUTPUT_FILE}"
"#pragma once\n#include <cstddef>\n#include <cstdint>\n"
"namespace betterdiff::server::embedded {\n"
"inline constexpr uint8_t kIndexHtmlData[] = { ${BYTE_LIST} 0x00 };\n"
"inline constexpr size_t kIndexHtmlSize = ${BYTE_LEN};\n"
"}  // namespace betterdiff::server::embedded\n")
]=])

file(
  WRITE "${BD_EMBED_CLIP_SCRIPT}"
  [=[
file(READ "${INPUT_FILE}" HEX_CONTENT HEX)
string(LENGTH "${HEX_CONTENT}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTE_LIST "${HEX_CONTENT}")
file(WRITE "${OUTPUT_FILE}"
"#pragma once\n#include <cstddef>\n#include <cstdint>\n"
"namespace betterdiff::tokenizers::embedded {\n"
"inline constexpr uint8_t kClipBpeZlibData[] = { ${BYTE_LIST} 0x00 };\n"
"inline constexpr size_t kClipBpeZlibSize = ${BYTE_LEN};\n"
"}  // namespace betterdiff::tokenizers::embedded\n")
]=])

add_custom_command(
  OUTPUT "${BD_EMBED_HDR}"
  COMMAND
    "${CMAKE_COMMAND}" "-DINPUT_FILE=${BD_WEB_HTML}" "-DOUTPUT_FILE=${BD_EMBED_HDR}" -P
    "${BD_EMBED_SCRIPT}"
  DEPENDS "${BD_WEB_HTML}" "${BD_EMBED_SCRIPT}"
  COMMENT "Embedding Studio Web UI (index.html) into binary"
  VERBATIM)

add_custom_command(
  OUTPUT "${BD_CLIP_HDR}"
  COMMAND
    "${CMAKE_COMMAND}" "-DINPUT_FILE=${BD_CLIP_ZLIB}" "-DOUTPUT_FILE=${BD_CLIP_HDR}" -P
    "${BD_EMBED_CLIP_SCRIPT}"
  DEPENDS "${BD_CLIP_ZLIB}" "${BD_EMBED_CLIP_SCRIPT}"
  COMMENT "Embedding OpenAI CLIP BPE vocab/merges into binary"
  VERBATIM)

add_custom_target(betterdiff_embed_webui DEPENDS "${BD_EMBED_HDR}" "${BD_CLIP_HDR}")

# ============================================================================
# Core Static Engine Library (100% Scratch C++20 + CUDA)
# ============================================================================
set(BETTERDIFF_CORE_SOURCES
    src/core/arena.cu
    src/core/lifecycle.cpp
    src/core/telemetry.cpp
    src/core/thread_pool.cpp
    src/formats/gguf_parser.cpp
    src/formats/safetensors_parser.cpp
    src/formats/model_inspector.cpp
    src/cuda/cuda_context.cu
    src/cuda/ping_pong_streamer.cu
    src/cuda/kernels_quant.cu
    src/cuda/kernels_attention.cu
    src/cuda/kernels_norms_acts.cu
    src/cuda/kernels_vae.cu
    src/cuda/kernels_vae3d.cu
    src/cuda/kernels_upscale.cu
    src/tokenizers/bpe_tokenizer.cpp
    src/tokenizers/spm_tokenizer.cpp
    src/pipelines/teacache.cu
    src/pipelines/pipeline_base.cu
    src/pipelines/sdxl_sd15_pipeline.cu
    src/pipelines/flux_pipeline.cu
    src/pipelines/sd3_pipeline.cu
    src/pipelines/qwen_image_pipeline.cu
    src/pipelines/wan_pipeline.cu
    src/pipelines/krea2_pipeline.cu
    src/pipelines/chroma_pipeline.cu
    src/pipelines/upscale_pipeline.cu
    src/server/png_encoder.cpp
    src/server/video_encoder.cpp
    src/server/http_ws_server.cpp)

add_library(betterdiff_engine STATIC ${BETTERDIFF_CORE_SOURCES})
add_dependencies(betterdiff_engine betterdiff_embed_webui)

target_include_directories(
  betterdiff_engine
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${BD_GEN_DIR}")

target_compile_options(
  betterdiff_engine
  PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
          $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -O3 -Xcompiler=-Wall,-Wextra>)

target_link_libraries(
  betterdiff_engine
  PUBLIC CUDA::cudart_static Threads::Threads ${CMAKE_DL_LIBS})

# ============================================================================
# Self-Contained Primary Executable: betterdiff
# ============================================================================
add_executable(betterdiff src/main.cpp)
target_compile_options(betterdiff PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>)
target_link_libraries(betterdiff PRIVATE betterdiff_engine)

# ============================================================================
# Internal CTest Verification Suite
# ============================================================================
if(BETTERDIFF_BUILD_TESTS)
  enable_testing()

  add_executable(test_formats_tokenizers_png tests/test_formats_tokenizers_png.cpp)
  target_link_libraries(test_formats_tokenizers_png PRIVATE betterdiff_engine)
  add_test(NAME test_formats_tokenizers_png COMMAND test_formats_tokenizers_png)
  set_tests_properties(test_formats_tokenizers_png PROPERTIES LABELS "host_safe")

  add_executable(test_cuda_kernels_parity tests/test_cuda_kernels_parity.cu)
  target_compile_options(test_cuda_kernels_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>)
  target_link_libraries(test_cuda_kernels_parity PRIVATE betterdiff_engine)
  add_test(NAME test_cuda_kernels_parity COMMAND test_cuda_kernels_parity)
  set_tests_properties(test_cuda_kernels_parity PROPERTIES LABELS "gpu")

  add_executable(test_lifecycle_and_ping_pong tests/test_lifecycle_and_ping_pong.cu)
  target_compile_options(test_lifecycle_and_ping_pong PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>)
  target_link_libraries(test_lifecycle_and_ping_pong PRIVATE betterdiff_engine)
  target_compile_definitions(
    test_lifecycle_and_ping_pong
    PRIVATE BETTERDIFF_BIN_PATH="$<TARGET_FILE:betterdiff>")
  add_test(NAME test_lifecycle_and_ping_pong COMMAND test_lifecycle_and_ping_pong)
  set_tests_properties(test_lifecycle_and_ping_pong PROPERTIES LABELS "gpu")
endif()
