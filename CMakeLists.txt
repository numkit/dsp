cmake_minimum_required(VERSION 3.20)
project(numkit_dsp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)
option(NUMKIT_DSP_BUILD_TESTS "Build numkit_dsp C++ unit tests" ON)

include(FetchContent)

if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

if(NOT TARGET keel::fft)
    find_package(keel_fft QUIET CONFIG)
    if(TARGET keel::keel_fft AND NOT TARGET keel::fft)
        add_library(keel::fft ALIAS keel::keel_fft)
    endif()
endif()
if(NOT TARGET keel::fft)
    set(KEEL_FFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(KEEL_FFT_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/fft" CACHE PATH "Local keel_fft checkout")
    endif()
    FetchContent_Declare(
        keel_fft
        GIT_REPOSITORY https://github.com/keelcpp/fft.git
        GIT_TAG        0b2cd2fe6d1c277437b809f4e9fba542d647e58d
    )
    FetchContent_MakeAvailable(keel_fft)
endif()

if(NOT TARGET stem::signal)
    find_package(stem_signal QUIET CONFIG)
    if(TARGET stem::stem_signal AND NOT TARGET stem::signal)
        add_library(stem::signal ALIAS stem::stem_signal)
    endif()
endif()
if(NOT TARGET stem::signal)
    set(STEM_SIGNAL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/signal/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_SIGNAL)
        set(FETCHCONTENT_SOURCE_DIR_STEM_SIGNAL "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/signal" CACHE PATH "Local stem_signal checkout")
    endif()
    FetchContent_Declare(
        stem_signal
        GIT_REPOSITORY https://github.com/stemcpp/signal.git
        GIT_TAG        27eb23ecd43cd8b1be8027b543b145f46f0d6ed1
    )
    FetchContent_MakeAvailable(stem_signal)
endif()

add_library(numkit_dsp STATIC
    src/fft.cpp
    src/fftn.cpp
    src/transforms.cpp
    src/convolution.cpp
    src/convn.cpp
    src/correlation.cpp
    src/filter.cpp
    src/impulse.cpp
    src/windows_metrics.cpp
    src/module.cpp
)
add_library(numkit::dsp ALIAS numkit_dsp)

target_compile_definitions(numkit_dsp PUBLIC NUMKIT_DSP_STATIC=1)

set(NUMKIT_DSP_AOT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/aot")
file(TO_CMAKE_PATH "${NUMKIT_DSP_AOT_INCLUDE_DIR}" NUMKIT_DSP_AOT_INCLUDE_DIR)
set(NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR "")
if(TARGET keel_fft)
    get_target_property(_dsp_kfft_sd keel_fft SOURCE_DIR)
    if(_dsp_kfft_sd AND EXISTS "${_dsp_kfft_sd}/include/keel/fft.h")
        set(NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR "${_dsp_kfft_sd}/include")
    endif()
endif()
if(NOT NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/fft/include/keel/fft.h")
    get_filename_component(NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/fft/include" ABSOLUTE)
endif()
file(TO_CMAKE_PATH "${NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR}" NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR)
set(NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR "")
if(TARGET stem_signal)
    get_target_property(_dsp_ssig_sd stem_signal SOURCE_DIR)
    if(_dsp_ssig_sd AND EXISTS "${_dsp_ssig_sd}/include/stem/signal.h")
        set(NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR "${_dsp_ssig_sd}/include")
    endif()
endif()
if(NOT NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/signal/include/stem/signal.h")
    get_filename_component(NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/signal/include" ABSOLUTE)
endif()
file(TO_CMAKE_PATH "${NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR}" NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/dsp_aot_paths.hpp"
"#pragma once\n"
"#define NUMKIT_DSP_AOT_INCLUDE_DIR \"${NUMKIT_DSP_AOT_INCLUDE_DIR}\"\n"
"#define NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR \"${NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR}\"\n"
"#define NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR \"${NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR}\"\n")

target_include_directories(numkit_dsp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_BINARY_DIR}/generated
)

include(GNUInstallDirs)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/aot/numkit"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

target_link_libraries(numkit_dsp
    PUBLIC  numkit_value stem::signal
    PRIVATE numkit_sys keel::fft
)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_dsp PUBLIC NUMKIT_WITH_SIMD=1)
endif()

if(MSVC)
    target_compile_options(numkit_dsp PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_dsp PRIVATE -Wall -Wextra -fPIC)
endif()

if(NUMKIT_DSP_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_dsp_test tests/cpp_api_test.cpp)
    target_link_libraries(numkit_dsp_test PRIVATE numkit_dsp numkit_sys GTest::gtest_main)
    if(MSVC)
        target_compile_options(numkit_dsp_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_dsp_test COMMAND numkit_dsp_test)
endif()
