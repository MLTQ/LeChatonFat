find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

foreach(_cuda_target CUDA::cudart CUDA::cublas CUDA::cublasLt)
  if(NOT TARGET ${_cuda_target})
    message(FATAL_ERROR "CUDAToolkit does not provide ${_cuda_target}")
  endif()
endforeach()

# Optional liburing for high-QD async O_DIRECT NVMe expert streaming.
find_path(LIBURING_INCLUDE_DIR liburing.h)
find_library(LIBURING_LIBRARY uring)
if(LIBURING_INCLUDE_DIR AND LIBURING_LIBRARY)
  add_library(lechaton_liburing INTERFACE)
  target_include_directories(lechaton_liburing INTERFACE ${LIBURING_INCLUDE_DIR})
  target_link_libraries(lechaton_liburing INTERFACE ${LIBURING_LIBRARY})
  target_compile_definitions(lechaton_liburing INTERFACE LECHATON_HAS_IO_URING=1)
  message(STATUS "LeChatonFat: liburing found (${LIBURING_LIBRARY}) — async io_uring enabled")
else()
  add_library(lechaton_liburing INTERFACE)
  target_compile_definitions(lechaton_liburing INTERFACE LECHATON_HAS_IO_URING=0)
  message(STATUS "LeChatonFat: liburing not found — falling back to O_DIRECT pread pool")
endif()

function(lechaton_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party)
endfunction()

function(lechaton_cuda_target target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
endfunction()
