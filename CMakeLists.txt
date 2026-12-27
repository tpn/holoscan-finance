# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# By default this is a pure Python module. The holoscan-cli build, run and test commands
# always configure and build it. `holoscan run` puts <build>/python/lib on PYTHONPATH.
# The native DAQIRI drain is built at run time, only in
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

option(FINANCE_BUILD_CCCL_TOPK "Build the optional CUB sparse-risk selectors" OFF)
if(FINANCE_BUILD_CCCL_TOPK)
    # Deterministic DeviceBatchedTopK needs Hopper or newer. Include PTX for
    # later devices even when no GPU is visible at configure time.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
        set(CMAKE_CUDA_ARCHITECTURES 90)
    endif()
    enable_language(CXX CUDA)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    # The wheel ships matching CUB, Thrust and libcu++ CMake packages beside
    # _headers/include. Locate it without loading Cutlass or creating a context.
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c
            "from importlib.metadata import distribution; print(distribution('cuda-coop-cutlass').locate_file('cuda/coop/cutlass/_headers'))"
        OUTPUT_VARIABLE _coop_headers OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    find_package(CCCL 3.5 CONFIG REQUIRED HINTS "${_coop_headers}" "$ENV{HOME}/src/cccl")
    add_library(_hf_cccl_topk MODULE python/holoscan_finance/marketdata/cccl_topk.cu)
    target_link_libraries(_hf_cccl_topk PRIVATE CCCL::CCCL)
    target_compile_definitions(_hf_cccl_topk PRIVATE CUB_DISABLE_TOPK_UNSUPPORTED_ARCH_ASSERT)
    set_target_properties(_hf_cccl_topk PROPERTIES
        PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${FINANCE_PYTHON_ROOT}"
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
endif()

if(FINANCE_BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
