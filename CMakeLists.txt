cmake_minimum_required(VERSION 3.20)
project(numkit_dsp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)
option(NUMKIT_DSP_BUILD_TESTS "Build numkit_dsp C++ unit tests" ON)

include(FetchContent)

if(NOT TARGET numkit_ops)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../ops/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ops" _deps/numkit_ops)
    else()
        FetchContent_Declare(
            numkit_ops
            GIT_REPOSITORY https://github.com/numkit/ops.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_ops)
    endif()
endif()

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
        GIT_TAG        e35e34a6ea2f180c872f61ea5ae856d0efdbe84a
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
        GIT_TAG        6c9c9a65be6de932dfdb2c5a5245fd4b955c62d2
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
    src/module.cpp
)
add_library(numkit::dsp ALIAS numkit_dsp)

target_compile_definitions(numkit_dsp PUBLIC NUMKIT_DSP_STATIC=1)

target_include_directories(numkit_dsp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_dsp
    PUBLIC  numkit_value numkit_ops stem::signal
    PRIVATE numkit_sys keel::fft
)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_dsp PUBLIC NUMKIT_WITH_SIMD=1)
    target_link_libraries(numkit_dsp PRIVATE hwy hwy_contrib)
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
    if(NUMKIT_WITH_SIMD)
        target_link_libraries(numkit_dsp_test PRIVATE hwy hwy_contrib)
    endif()
    if(MSVC)
        target_compile_options(numkit_dsp_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_dsp_test COMMAND numkit_dsp_test)
endif()
