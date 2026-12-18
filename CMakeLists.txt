cmake_minimum_required(VERSION 3.28)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "75;89" CACHE STRING "CUDA architectures to build (75;89, 89, or 120a)")
endif()

if(CMAKE_CUDA_ARCHITECTURES MATCHES "120a" AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES "89")
  add_compile_definitions(LECHATON_HAS_SM90=1 LECHATON_HAS_SM120=1)
else()
  add_compile_definitions(LECHATON_HAS_SM90=0 LECHATON_HAS_SM120=0)
endif()

if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  foreach(_nvcc /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc)
    if(EXISTS ${_nvcc})
      set(CMAKE_CUDA_COMPILER ${_nvcc} CACHE FILEPATH "CUDA compiler")
      break()
    endif()
  endforeach()
endif()

project(lechaton VERSION 0.1.0 LANGUAGES C CXX CUDA)

option(LECHATON_BUILD_TESTS "Build LeChatonFat unit and FP64 oracle tests" OFF)
option(LECHATON_BUILD_APPS "Build LeChatonFat executables (inspect, bench, gen, serve)" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS lechaton_link=1)
  set(CMAKE_JOB_POOL_LINK lechaton_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(third_party)

function(lechaton_add_component dir)
  if(EXISTS ${PROJECT_SOURCE_DIR}/${dir}/CMakeLists.txt)
    add_subdirectory(${dir})
  endif()
endfunction()

lechaton_add_component(src/core)
lechaton_add_component(src/text)
lechaton_add_component(src/cache)

set(LECHATON_KERNEL_AREAS common resid gdp dsa moe head)
foreach(area ${LECHATON_KERNEL_AREAS})
  lechaton_add_component(src/kernels/${area})
endforeach()
add_library(lechaton_kernels INTERFACE)
foreach(area ${LECHATON_KERNEL_AREAS})
  if(TARGET lechaton_kernels_${area})
    target_link_libraries(lechaton_kernels INTERFACE lechaton_kernels_${area})
  endif()
endforeach()

lechaton_add_component(src/model)

if(LECHATON_BUILD_APPS)
  foreach(app inspect bench gen serve)
    lechaton_add_component(apps/${app})
  endforeach()
endif()

if(LECHATON_BUILD_TESTS)
  enable_testing()
  lechaton_add_component(tests)
endif()
