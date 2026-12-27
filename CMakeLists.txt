# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# By default this is a pure Python module. CMake provides glue for holoscan-cli: `holoscan build|run|test`
# always configure and build this project, and `holoscan run` puts <build>/python/lib on
# PYTHONPATH. Only optional CUDA targets need a compiler. The DAQIRI drain is built in
# DAQIRI images, because it must match the installed DAQIRI and pybind11 ABI.
cmake_minimum_required(VERSION 3.24)

project(holoscan_finance
    VERSION 1.0.0
    DESCRIPTION "Holoscan Module for Financial Services Industry: streaming financial-services applications on Holoscan SDK 5"
    LANGUAGES NONE)

if(NOT DEFINED FINANCE_BUILD_TESTING)
    set(FINANCE_BUILD_TESTING ${PROJECT_IS_TOP_LEVEL}
        CACHE BOOL "Register the module's pytest suite with CTest")
endif()

# --- Stage the canonical package for build-tree imports -----------------------
# <build>/python/lib/holoscan_finance -> ../../../../python/holoscan_finance (relative
# symlink, valid on the host and inside the dev container), plus a minimal dist-info whose
# entry point makes Holoscan Core publish holoscan.finance. The distribution name matches
# pyproject.toml, so an installed wheel and the build tree never register the alias twice
# (importlib.metadata de-duplicates by name).
set(FINANCE_PYTHON_ROOT "${CMAKE_BINARY_DIR}/python/lib")
file(MAKE_DIRECTORY "${FINANCE_PYTHON_ROOT}")
file(RELATIVE_PATH _pkg_rel "${FINANCE_PYTHON_ROOT}" "${PROJECT_SOURCE_DIR}/python/holoscan_finance")
file(REMOVE "${FINANCE_PYTHON_ROOT}/holoscan_finance")
file(CREATE_LINK "${_pkg_rel}" "${FINANCE_PYTHON_ROOT}/holoscan_finance" SYMBOLIC)
set(_dist "${FINANCE_PYTHON_ROOT}/holoscan_finance-${PROJECT_VERSION}.dist-info")
file(GLOB _stale LIST_DIRECTORIES true "${FINANCE_PYTHON_ROOT}/holoscan_finance-*.dist-info")
if(_stale)
    file(REMOVE_RECURSE ${_stale})
endif()
file(WRITE "${_dist}/METADATA"
    "Metadata-Version: 2.1\nName: holoscan-finance\nVersion: ${PROJECT_VERSION}\n")
file(WRITE "${_dist}/entry_points.txt" "[holoscan.modules]\nfinance = holoscan_finance\n")

if(FINANCE_BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()

option(FINANCE_BUILD_ROUTER "Build the optional CompactPilot SBE v1 decoder" OFF)
option(HOLOSCAN_FINANCE_WITH_PERFECTHASH "Enable the CompactPilot router" OFF)
if(HOLOSCAN_FINANCE_WITH_PERFECTHASH OR FINANCE_BUILD_ROUTER)
    enable_language(CXX CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(PerfectHash CONFIG REQUIRED)
    find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
    # Compile the same warp decoder and XML-derived offsets used by CuPy.
    set(md "${PROJECT_SOURCE_DIR}/python/holoscan_finance/marketdata")
    add_custom_command(OUTPUT sbe.cuh
        COMMAND "${Python3_EXECUTABLE}" -B -c
            "from holoscan_finance.marketdata.gpu_sbe import _SOURCE; from pathlib import Path; Path(r'${CMAKE_CURRENT_BINARY_DIR}/sbe.cuh').write_text(_SOURCE)"
        DEPENDS "${md}/gpu_sbe.py" "${md}/sbe_codec.py" "${md}/sbe_schema.xml" "${md}/sbe_schema_v1.xml"
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/python" VERBATIM)
    Python3_add_library(hf_router MODULE WITH_SOABI "${md}/router.cu" sbe.cuh)
    target_include_directories(hf_router PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(hf_router PRIVATE PerfectHash::PerfectHashCuda CUDA::cudart)
    set_target_properties(hf_router PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                          INSTALL_RPATH "$ORIGIN")
    target_compile_options(hf_router PRIVATE --fmad=false)
    install(TARGETS hf_router LIBRARY DESTINATION lib)
endif()

include(cmake/TopK.cmake)
