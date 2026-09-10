cmake_minimum_required(VERSION 3.13)
project(iopdll_custom LANGUAGES CXX)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|AppleClang")
    message(FATAL_ERROR "Only GNU g++ and Apple Clang are supported!")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Only 64-bit systems are supported!")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Ofast -ftree-vectorize -funroll-loops)
add_compile_definitions(NDEBUG LONGDOUBLE_PROB LONGLONG_COST WCSPFORMATONLY Boost=OFF)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options(
        -fopenmp -Wno-use-after-free -Wno-class-memaccess -Wno-psabi
        -Wno-volatile -Wno-deprecated-enum-enum-conversion -Wmaybe-uninitialized
    )
    add_link_options(-fopenmp)
elseif(APPLE)
    # Apple Clang does not ship an OpenMP runtime. Locate Homebrew's libomp on
    # both Apple Silicon and Intel Macs and apply it to all subdirectory targets.
    find_path(LIBOMP_INCLUDE_DIR omp.h
        HINTS /opt/homebrew/opt/libomp/include /usr/local/opt/libomp/include
        REQUIRED)
    find_library(LIBOMP_LIBRARY omp
        HINTS /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib
        NO_DEFAULT_PATH REQUIRED)
    include_directories(SYSTEM "${LIBOMP_INCLUDE_DIR}")
    add_compile_options(-Xclang -fopenmp)
    link_libraries("${LIBOMP_LIBRARY}")
endif()

if(NOT APPLE)
    set(CMAKE_FIND_LIBRARY_SUFFIXES ".a")
    add_compile_options(-static -static-libgcc -static-libstdc++)
    add_link_options(-static -static-libgcc -static-libstdc++)
endif ()

add_subdirectory(toulbar)
add_subdirectory(sysinfo)

set(EXE_NAME iopddl)
add_executable(${EXE_NAME} main.cpp)
target_link_libraries(${EXE_NAME} PRIVATE tb2-archive sysinfo)
target_include_directories(${EXE_NAME} PRIVATE "toulbar/src")
