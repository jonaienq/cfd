cmake_minimum_required(VERSION 3.25)
project(cfd VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON) # POSIX/Darwin/GNU syscall APIs alongside C23

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_compile_definitions(_GNU_SOURCE)
endif()

option(CFD_ENABLE_PCRE2 "Enable PCRE2 JIT regex backend" ON)
option(CFD_ENABLE_LTO "Enable Link-Time Optimization" ON)
option(CFD_NATIVE_ARCH "Optimize for host CPU (-mcpu=native / -march=native)" ON)
option(CFD_PGO_GENERATE "Build with Clang IR PGO instrumentation" OFF)
set(CFD_PGO_USE "" CACHE FILEPATH "Path to merged .profdata file for PGO")
option(CFD_USE_GETATTRLISTBULK "Use macOS getattrlistbulk for all directory reads" OFF)

find_package(Threads REQUIRED)

set(CFD_SOURCES
    src/main.c
    src/cli.c
    src/simd.c
    src/matcher.c
    src/ignore.c
    src/walk.c
    src/output.c
    src/git_index.c
)

add_executable(cfd ${CFD_SOURCES})
target_include_directories(cfd PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(cfd PRIVATE Threads::Threads)

# Strict C23 warnings
target_compile_options(cfd PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wstrict-prototypes
    -Wmissing-prototypes
    -Wundef
)
if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(cfd PRIVATE -Wno-gnu-zero-variadic-macro-arguments)
endif()

if(CFD_USE_GETATTRLISTBULK)
    target_compile_definitions(cfd PRIVATE CFD_FORCE_GETATTRLISTBULK=1)
endif()

# PCRE2 discovery
if(CFD_ENABLE_PCRE2)
    find_program(PCRE2_CONFIG pcre2-config)
    if(PCRE2_CONFIG)
        execute_process(COMMAND ${PCRE2_CONFIG} --prefix OUTPUT_VARIABLE PCRE2_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
        find_path(PCRE2_INCLUDE_DIR pcre2.h HINTS "${PCRE2_PREFIX}/include" /opt/homebrew/include /usr/local/include)
        find_library(PCRE2_LIBRARY pcre2-8 HINTS "${PCRE2_PREFIX}/lib" /opt/homebrew/lib /usr/local/lib)
    else()
        find_path(PCRE2_INCLUDE_DIR pcre2.h HINTS /opt/homebrew/include /usr/local/include /usr/include)
        find_library(PCRE2_LIBRARY pcre2-8 HINTS /opt/homebrew/lib /usr/local/lib /usr/lib)
    endif()
    if(PCRE2_INCLUDE_DIR AND PCRE2_LIBRARY)
        message(STATUS "PCRE2 found (lazy dlopen): ${PCRE2_LIBRARY}")
        target_compile_definitions(cfd PRIVATE
            CFD_HAVE_PCRE2=1
            CFD_PCRE2_DLOPEN=1
            CFD_PCRE2_LIB_PATH="${PCRE2_LIBRARY}"
            PCRE2_CODE_UNIT_WIDTH=8
        )
        target_include_directories(cfd PRIVATE ${PCRE2_INCLUDE_DIR})
        target_link_libraries(cfd PRIVATE ${CMAKE_DL_LIBS})
    else()
        message(WARNING "PCRE2 not found; falling back to POSIX regex")
    endif()
endif()

# Architecture & Optimization flags for Release builds
if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    target_compile_options(cfd PRIVATE -O3 -fno-math-errno -fomit-frame-pointer)
    if(CFD_NATIVE_ARCH)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
            target_compile_options(cfd PRIVATE -mcpu=native)
        else()
            target_compile_options(cfd PRIVATE -march=native)
        endif()
    endif()
    if(CFD_ENABLE_LTO)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang")
            target_compile_options(cfd PRIVATE -flto=full)
            target_link_options(cfd PRIVATE -flto=full)
        else()
            target_compile_options(cfd PRIVATE -flto=auto)
            target_link_options(cfd PRIVATE -flto=auto)
        endif()
    endif()
    if(APPLE AND CMAKE_BUILD_TYPE STREQUAL "Release")
        target_link_options(cfd PRIVATE -Wl,-dead_strip)
    endif()
endif()

# Profile-Guided Optimization (Clang IR PGO / GCC PGO)
if(CFD_PGO_GENERATE)
    if(CMAKE_C_COMPILER_ID MATCHES "Clang")
        target_compile_options(cfd PRIVATE -fprofile-instr-generate)
        target_link_options(cfd PRIVATE -fprofile-instr-generate)
    else()
        target_compile_options(cfd PRIVATE -fprofile-generate)
        target_link_options(cfd PRIVATE -fprofile-generate)
    endif()
    target_compile_definitions(cfd PRIVATE CFD_PGO_GENERATE=1)
elseif(CFD_PGO_USE)
    if(CMAKE_C_COMPILER_ID MATCHES "Clang")
        target_compile_options(cfd PRIVATE -fprofile-instr-use=${CFD_PGO_USE} -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
        target_link_options(cfd PRIVATE -fprofile-instr-use=${CFD_PGO_USE})
    else()
        target_compile_options(cfd PRIVATE -fprofile-use=${CFD_PGO_USE} -fprofile-correction)
        target_link_options(cfd PRIVATE -fprofile-use=${CFD_PGO_USE})
    endif()
endif()

# Unit tests
enable_testing()
add_executable(cfd_tests
    tests/test_unit.c
    src/simd.c
    src/matcher.c
    src/ignore.c
    src/cli.c
    src/output.c
    src/git_index.c
)
target_include_directories(cfd_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(cfd_tests PRIVATE Threads::Threads)
target_compile_options(cfd_tests PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
if(PCRE2_INCLUDE_DIR AND PCRE2_LIBRARY)
    target_compile_definitions(cfd_tests PRIVATE
        CFD_HAVE_PCRE2=1
        CFD_PCRE2_DLOPEN=1
        CFD_PCRE2_LIB_PATH="${PCRE2_LIBRARY}"
        PCRE2_CODE_UNIT_WIDTH=8
    )
    target_include_directories(cfd_tests PRIVATE ${PCRE2_INCLUDE_DIR})
    target_link_libraries(cfd_tests PRIVATE ${CMAKE_DL_LIBS})
endif()
add_test(NAME cfd_unit_tests COMMAND cfd_tests)

# Integration tests
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME cfd_integration_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_integration.py --cfd $<TARGET_FILE:cfd>
    )
endif()
