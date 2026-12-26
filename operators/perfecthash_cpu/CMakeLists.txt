# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

pybind11_add_module(_perfecthash_cpu NO_EXTRAS module.cpp router.cpp)
target_compile_features(_perfecthash_cpu PRIVATE cxx_std_17)
target_compile_options(_perfecthash_cpu PRIVATE -ffp-contract=off -fno-fast-math)
target_link_libraries(_perfecthash_cpu PRIVATE PerfectHash::PerfectHashOnlineCore OpenMP::OpenMP_CXX)
set_target_properties(_perfecthash_cpu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${FINANCE_PYTHON_ROOT}/holoscan_finance")
