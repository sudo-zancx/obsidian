cmake_minimum_required(VERSION 3.20)
project(obsidian LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Output binaries cleanly into bin/ (matching Basalt layout) while keeping build/ targets usable
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(OBSIDIAN_HAS_METAL ON)
else()
    set(OBSIDIAN_HAS_METAL OFF)
endif()

set(CORE_SOURCES
    src/core/basalt_format.cpp
    src/core/config.cpp
    src/core/model.cpp
    src/core/tokenizer.cpp
    src/core/engine.cpp
    src/spec/dflash2.cpp
    src/vision/vision.cpp
    src/audio/audio.cpp
    src/cpu/cpu_backend.cpp
    src/serve/http_server.cpp
)

add_library(obsidian_core STATIC ${CORE_SOURCES})
target_include_directories(obsidian_core PUBLIC include)

if(MSVC)
    target_compile_options(obsidian_core PRIVATE /O2 /W3 /wd4244 /wd4267 /wd4996)
    target_compile_options(obsidian_core PUBLIC /arch:AVX2)
    target_link_libraries(obsidian_core PUBLIC ws2_32)
elseif(WIN32)
    target_compile_options(obsidian_core PRIVATE -O3 -Wall -Wno-sign-compare -Wno-unused-function)
    target_compile_options(obsidian_core PUBLIC -mavx2 -mfma)
    target_link_libraries(obsidian_core PUBLIC ws2_32)
else()
    target_compile_options(obsidian_core PRIVATE -O3 -Wall -Wno-sign-compare -Wno-unused-function)
    if(APPLE)
        target_compile_options(obsidian_core PUBLIC -mcpu=apple-m1)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(obsidian_core PUBLIC -mavx2 -mfma)
    endif()
    target_link_libraries(obsidian_core PUBLIC pthread)
endif()

if(OBSIDIAN_HAS_METAL)
    target_compile_definitions(obsidian_core PUBLIC OBSIDIAN_HAS_METAL=1)
    add_library(obsidian_metal STATIC src/metal/metal_backend.mm)
    target_include_directories(obsidian_metal PUBLIC include)
    target_compile_options(obsidian_metal PRIVATE -O3 -fobjc-arc -fno-objc-exceptions)
    target_link_libraries(obsidian_metal PUBLIC obsidian_core "-framework Metal" "-framework Foundation" "-framework ImageIO" "-framework CoreGraphics")

    set(METAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels")
    target_compile_definitions(obsidian_metal PRIVATE OBSIDIAN_METAL_KERNELS_DIR="${METAL_DIR}")

    execute_process(
        COMMAND xcrun -sdk macosx --find metal
        RESULT_VARIABLE METAL_FIND_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(METAL_FIND_RC EQUAL 0)
        set(OBSIDIAN_BUILD_METALLIB ON)
        set(METAL_SHADERS
            nvfp4_moe
            dense_i8_fp8
            gdn
            qsa
            ple_router
            prefill_gemm
            dflash2
            vision
            audio
        )
        set(AIR_FILES "")
        foreach(SH ${METAL_SHADERS})
            set(SRC "${METAL_DIR}/${SH}.metal")
            set(AIR "${CMAKE_BINARY_DIR}/${SH}.air")
            add_custom_command(
                OUTPUT "${AIR}"
                COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -I "${METAL_DIR}" -c "${SRC}" -o "${AIR}"
                DEPENDS "${SRC}" "${METAL_DIR}/common.metal"
                COMMENT "Compiling Metal shader ${SH}.metal -> ${SH}.air"
            )
            list(APPEND AIR_FILES "${AIR}")
        endforeach()

        set(METALLIB "${CMAKE_BINARY_DIR}/obsidian.metallib")
        add_custom_command(
            OUTPUT "${METALLIB}"
            COMMAND xcrun -sdk macosx metallib ${AIR_FILES} -o "${METALLIB}"
            DEPENDS ${AIR_FILES}
            COMMENT "Linking Apple Silicon Metal library -> obsidian.metallib"
        )
        add_custom_target(obsidian_shaders ALL DEPENDS "${METALLIB}")
    else()
        set(OBSIDIAN_BUILD_METALLIB OFF)
        message(STATUS "Obsidian: xcrun metal not found (CLT-only macOS); runtime Metal shader compilation enabled from ${METAL_DIR}")
    endif()
endif()

add_executable(obsidian src/main.cpp)
add_executable(obsidian-bench src/bench.cpp)
add_executable(test_kernels tests/test_kernels.cpp)
add_executable(test_metal_parity tests/test_metal_parity.cpp)

if(OBSIDIAN_HAS_METAL)
    foreach(TGT obsidian obsidian-bench test_kernels test_metal_parity)
        target_link_libraries(${TGT} PRIVATE obsidian_metal)
        if(OBSIDIAN_BUILD_METALLIB)
            add_dependencies(${TGT} obsidian_shaders)
        endif()
    endforeach()
else()
    foreach(TGT obsidian obsidian-bench test_kernels test_metal_parity)
        target_link_libraries(${TGT} PRIVATE obsidian_core)
    endforeach()
endif()
