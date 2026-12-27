# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

option(FINANCE_BUILD_TOPK "Build the optional CCCL sparse risk selector" OFF)
if(FINANCE_BUILD_TOPK)
    enable_language(CXX CUDA)
    set(CCCL_ROOT "$ENV{CCCL_ROOT}" CACHE PATH "CCCL checkout or installed header bundle")
    if(NOT CCCL_ROOT)
        # Locate the wheel's own CMake package without importing its CUDA stack.
        find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c
                "from importlib.metadata import distribution; print(distribution('cuda-coop-cutlass').locate_file('cuda/coop/cutlass/_headers'))"
            OUTPUT_VARIABLE CCCL_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(NOT CCCL_ROOT)
            message(FATAL_ERROR "Set CCCL_ROOT to CCCL >= 3.5 or install cuda-coop-cutlass")
        endif()
    endif()
    find_package(CCCL 3.5 CONFIG REQUIRED PATHS "${CCCL_ROOT}" NO_DEFAULT_PATH)
    add_library(hf_topk SHARED "${PROJECT_SOURCE_DIR}/python/holoscan_finance/marketdata/topk.cu")
    target_link_libraries(hf_topk PRIVATE CCCL::CCCL)
    set_target_properties(hf_topk PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    install(TARGETS hf_topk LIBRARY DESTINATION lib)
endif()
