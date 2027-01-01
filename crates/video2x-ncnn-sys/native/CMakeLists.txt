cmake_minimum_required(VERSION 3.16)
project(video2x_ncnn LANGUAGES C CXX)

# One self-contained shared library that holds ncnn, the three model wrappers
# (Real-ESRGAN, Real-CUGAN, RIFE) and a small C API on top of them. The Rust
# side links only this library.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(V2X_THIRD_PARTY_DIR "" CACHE PATH "Path to the video2x third_party directory")
option(V2X_SYSTEM_NCNN "Use a system-provided ncnn instead of the bundled submodule" OFF)

if(NOT EXISTS "${V2X_THIRD_PARTY_DIR}/librife_ncnn_vulkan/src/rife.cpp")
    message(FATAL_ERROR
        "Model wrapper sources not found under '${V2X_THIRD_PARTY_DIR}'. "
        "Run: git submodule update --init --recursive")
endif()

set(REALESRGAN_DIR "${V2X_THIRD_PARTY_DIR}/librealesrgan_ncnn_vulkan/src")
set(REALCUGAN_DIR "${V2X_THIRD_PARTY_DIR}/librealcugan_ncnn_vulkan/src")
set(RIFE_DIR "${V2X_THIRD_PARTY_DIR}/librife_ncnn_vulkan/src")

find_package(Threads)
find_package(OpenMP)

# --- ncnn -------------------------------------------------------------------
if(V2X_SYSTEM_NCNN)
    find_package(ncnn REQUIRED)
else()
    set(NCNN_VULKAN ON CACHE BOOL "" FORCE)
    set(NCNN_VULKAN_ONLINE_SPIRV ON CACHE BOOL "" FORCE)
    set(NCNN_INSTALL_SDK OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(NCNN_PIXEL_ROTATE OFF CACHE BOOL "" FORCE)
    set(NCNN_PIXEL_AFFINE OFF CACHE BOOL "" FORCE)
    set(NCNN_PIXEL_DRAWING OFF CACHE BOOL "" FORCE)
    set(NCNN_DISABLE_RTTI ON CACHE BOOL "" FORCE)
    set(NCNN_DISABLE_EXCEPTION ON CACHE BOOL "" FORCE)
    set(NCNN_INT8 OFF CACHE BOOL "" FORCE)
    set(NCNN_SHARED_LIB OFF CACHE BOOL "" FORCE)
    set(NCNN_PYTHON OFF CACHE BOOL "" FORCE)
    set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
    add_subdirectory("${V2X_THIRD_PARTY_DIR}/ncnn" ncnn EXCLUDE_FROM_ALL)
endif()

# --- shaders ----------------------------------------------------------------
set(GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${GENERATED_DIR}")
set(SHADER_HEADERS)

# Real-CUGAN and RIFE embed the GLSL text; ncnn compiles it at run time.
function(v2x_embed_shader SRC_DIR SHADER)
    get_filename_component(NAME_WE "${SHADER}" NAME_WE)
    set(HEADER "${GENERATED_DIR}/${NAME_WE}.comp.hex.h")
    add_custom_command(
        OUTPUT "${HEADER}"
        COMMAND ${CMAKE_COMMAND}
            "-DSHADER_SRC=${SRC_DIR}/${SHADER}"
            "-DSHADER_COMP_HEADER=${HEADER}"
            -P "${SRC_DIR}/generate_shader_comp_header.cmake"
        WORKING_DIRECTORY "${GENERATED_DIR}"
        DEPENDS "${SRC_DIR}/${SHADER}"
        COMMENT "Embedding shader ${SHADER}"
        VERBATIM
    )
    set(SHADER_HEADERS ${SHADER_HEADERS} "${HEADER}" PARENT_SCOPE)
endfunction()

foreach(S realcugan_preproc realcugan_postproc realcugan_4x_postproc
          realcugan_preproc_tta realcugan_postproc_tta realcugan_4x_postproc_tta)
    v2x_embed_shader("${REALCUGAN_DIR}" "${S}.comp")
endforeach()

foreach(S rife_preproc rife_postproc rife_preproc_tta rife_postproc_tta
          rife_flow_tta_avg rife_v2_flow_tta_avg rife_v4_flow_tta_avg
          rife_flow_tta_temporal_avg rife_v2_flow_tta_temporal_avg
          rife_v4_flow_tta_temporal_avg rife_out_tta_temporal_avg
          rife_v4_timestep rife_v4_timestep_tta warp warp_pack4)
    v2x_embed_shader("${RIFE_DIR}" "${S}.comp")
endforeach()

# Real-ESRGAN embeds SPIR-V that is compiled at build time.
find_program(GLSLANG_EXECUTABLE NAMES glslangValidator glslang
    PATHS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
if(NOT GLSLANG_EXECUTABLE)
    message(FATAL_ERROR
        "glslangValidator not found. Install glslang (Vulkan SDK, 'glslang-tools' on "
        "Debian/Ubuntu, 'mingw-w64-ucrt-x86_64-glslang' on MSYS2).")
endif()

function(v2x_compile_spirv SHADER)
    get_filename_component(NAME_WE "${SHADER}" NAME_WE)
    set(VARIANTS "" "_fp16s" "_int8s")
    set(DEFS_ "")
    set(DEFS__fp16s "-DNCNN_fp16_storage=1")
    set(DEFS__int8s "-DNCNN_fp16_storage=1" "-DNCNN_int8_storage=1")
    foreach(V IN LISTS VARIANTS)
        set(HEADER "${GENERATED_DIR}/${NAME_WE}${V}.spv.hex.h")
        add_custom_command(
            OUTPUT "${HEADER}"
            COMMAND "${GLSLANG_EXECUTABLE}" ${DEFS_${V}} -V -s -x -o "${HEADER}"
                "${REALESRGAN_DIR}/${SHADER}"
            DEPENDS "${REALESRGAN_DIR}/${SHADER}"
            COMMENT "Compiling SPIR-V ${NAME_WE}${V}"
            VERBATIM
        )
        list(APPEND SHADER_HEADERS "${HEADER}")
    endforeach()
    set(SHADER_HEADERS ${SHADER_HEADERS} PARENT_SCOPE)
endfunction()

foreach(S realesrgan_preproc realesrgan_postproc realesrgan_preproc_tta realesrgan_postproc_tta)
    v2x_compile_spirv("${S}.comp")
endforeach()

# --- the library ------------------------------------------------------------
add_library(video2x_ncnn SHARED
    shim.cpp
    "${REALESRGAN_DIR}/realesrgan.cpp"
    "${REALCUGAN_DIR}/realcugan.cpp"
    "${RIFE_DIR}/rife.cpp"
    "${RIFE_DIR}/warp.cpp"
    ${SHADER_HEADERS}
)

target_compile_definitions(video2x_ncnn PRIVATE
    V2X_NCNN_BUILD
    LIBREALESRGAN_EXPORTS
    LIBREALCUGAN_EXPORTS
    LIBRIFE_EXPORTS
    NOMINMAX
)

target_include_directories(video2x_ncnn PRIVATE
    "${GENERATED_DIR}"
    "${REALESRGAN_DIR}"
    "${REALCUGAN_DIR}"
    "${RIFE_DIR}"
)

target_link_libraries(video2x_ncnn PRIVATE ncnn)
if(OpenMP_CXX_FOUND)
    target_link_libraries(video2x_ncnn PRIVATE OpenMP::OpenMP_CXX)
endif()
if(Threads_FOUND)
    target_link_libraries(video2x_ncnn PRIVATE Threads::Threads)
endif()

if(NOT MSVC)
    set_target_properties(video2x_ncnn PROPERTIES CXX_VISIBILITY_PRESET hidden)
    target_compile_options(video2x_ncnn PRIVATE -O3)
    # ncnn exports -fno-exceptions to its users; the C API boundary needs
    # try/catch so nothing can unwind into Rust.
    set_source_files_properties(shim.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions")
endif()

if(MINGW)
    # Fold the GCC runtime into the DLL so it only depends on system libraries.
    target_link_options(video2x_ncnn PRIVATE -static -static-libgcc -static-libstdc++)
endif()

set_target_properties(video2x_ncnn PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out"
)
foreach(CFG RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
    set_target_properties(video2x_ncnn PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_${CFG} "${CMAKE_BINARY_DIR}/out"
        LIBRARY_OUTPUT_DIRECTORY_${CFG} "${CMAKE_BINARY_DIR}/out"
        ARCHIVE_OUTPUT_DIRECTORY_${CFG} "${CMAKE_BINARY_DIR}/out"
    )
endforeach()
