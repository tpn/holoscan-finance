# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Default Python-only build for holoscan-cli: `holoscan build|run|test`
# always configure and build this project, and `holoscan run` puts <build>/python/lib on
# PYTHONPATH. By default nothing is compiled. The native DAQIRI drain is built at run
# time only in DAQIRI images to match the installed DAQIRI and pybind11 ABI.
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
option(HOLOSCAN_FINANCE_NATIVE_CPU "Build the native CPU replay backend" OFF)
option(FINANCE_PERFECTHASH_CPU "Alias for HOLOSCAN_FINANCE_NATIVE_CPU" OFF)
option(HOLOSCAN_FINANCE_NATIVE_WIRE "Build native UDP and optional RoCE UD ingest" OFF)
if(FINANCE_PERFECTHASH_CPU)
    set(HOLOSCAN_FINANCE_NATIVE_CPU ON)
endif()
if(HOLOSCAN_FINANCE_NATIVE_CPU OR HOLOSCAN_FINANCE_NATIVE_WIRE)
    enable_language(CXX)
    # Use one interpreter and ABI for both modules and the CTest suite.
    find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
endif()
set(_pkg "${FINANCE_PYTHON_ROOT}/holoscan_finance")
if(HOLOSCAN_FINANCE_NATIVE_CPU)
    # Leave the source tree untouched. Stage links one level deeper so the module and
    # the canonical Python sources are siblings, even in concurrent ABI-specific builds.
    if(IS_SYMLINK "${_pkg}")
        file(REMOVE "${_pkg}")
    endif()
    file(MAKE_DIRECTORY "${_pkg}")
    file(GLOB _children CONFIGURE_DEPENDS RELATIVE "${PROJECT_SOURCE_DIR}/python/holoscan_finance"
        "python/holoscan_finance/*")
    foreach(_child IN LISTS _children)
        if(NOT _child MATCHES "^(__pycache__|_perfecthash_cpu[.])")
            file(RELATIVE_PATH _rel "${_pkg}" "${PROJECT_SOURCE_DIR}/python/holoscan_finance/${_child}")
            file(CREATE_LINK "${_rel}" "${_pkg}/${_child}" SYMBOLIC)
        endif()
    endforeach()
    add_subdirectory(operators/perfecthash_cpu)
else()
    if(IS_DIRECTORY "${_pkg}" AND NOT IS_SYMLINK "${_pkg}")
        message(FATAL_ERROR "Use a separate build directory for the Python-only build")
    endif()
    file(RELATIVE_PATH _pkg_rel "${FINANCE_PYTHON_ROOT}" "${PROJECT_SOURCE_DIR}/python/holoscan_finance")
    file(REMOVE "${_pkg}")
    file(CREATE_LINK "${_pkg_rel}" "${_pkg}" SYMBOLIC)
endif()
if(HOLOSCAN_FINANCE_NATIVE_WIRE)
    add_subdirectory(python/holoscan_finance/ingest/native/wire)
    set_target_properties(_hf_wire PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${FINANCE_PYTHON_ROOT}")
    set_target_properties(wire_verify PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${FINANCE_PYTHON_ROOT}")
else()
    file(GLOB _wire_modules "${FINANCE_PYTHON_ROOT}/_hf_wire*.so")
    if(_wire_modules)
        message(FATAL_ERROR "Use a separate build directory to disable native wire ingest")
    endif()
endif()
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
