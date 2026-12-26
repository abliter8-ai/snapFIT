cmake_minimum_required(VERSION 3.16)
project(snapfit_coprocessor C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

if(NOT DEFINED SNAPFIT_HEXAGON_DIR OR SNAPFIT_HEXAGON_DIR STREQUAL "")
    if(DEFINED ENV{SNAPFIT_HEXAGON_DIR} AND NOT "$ENV{SNAPFIT_HEXAGON_DIR}" STREQUAL "")
        set(SNAPFIT_HEXAGON_DIR "$ENV{SNAPFIT_HEXAGON_DIR}")
    endif()
endif()

if(NOT SNAPFIT_HEXAGON_DIR OR NOT EXISTS "${SNAPFIT_HEXAGON_DIR}/include")
    message(FATAL_ERROR "SNAPFIT_HEXAGON_DIR must point to a Hexagon ggml runtime prefix containing include/ and lib/")
endif()

find_library(HEX_GGML_LIB NAMES ggml PATHS "${SNAPFIT_HEXAGON_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(HEX_GGML_BASE_LIB NAMES ggml-base PATHS "${SNAPFIT_HEXAGON_DIR}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(npud
    npud.c
    npud_guard.cpp
)
target_include_directories(npud PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${SNAPFIT_HEXAGON_DIR}/include"
)
target_compile_options(npud PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(npud PRIVATE
    "${HEX_GGML_LIB}"
    "${HEX_GGML_BASE_LIB}"
    dl
    m
    pthread
)
set_target_properties(npud PROPERTIES
    BUILD_RPATH "${SNAPFIT_HEXAGON_DIR}/lib"
    INSTALL_RPATH "${SNAPFIT_HEXAGON_DIR}/lib"
)
