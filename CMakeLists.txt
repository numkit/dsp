cmake_minimum_required(VERSION 3.20)
project(numkit_dsp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)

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
        GIT_TAG        f4875864b6bf0589da025be3d5bf5ae9f1915f81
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
        GIT_TAG        aba36656881f069096839321cfa9519a28428dd5
    )
    FetchContent_MakeAvailable(stem_signal)
endif()

add_library(numkit_dsp STATIC
    src/conv.cpp
    src/iir_filter.cpp
    src/transforms/fft.cpp
    src/transforms/transform_helpers.cpp
    src/convolution/convolution.cpp
    src/digital_filtering/filter.cpp
)
add_library(numkit::dsp ALIAS numkit_dsp)

target_include_directories(numkit_dsp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_dsp
    PUBLIC numkit_value numkit_ops stem::signal
    PRIVATE keel::fft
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
