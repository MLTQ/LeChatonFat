add_library(lechaton_kernels_dsa STATIC
  dsa.cu
)
lechaton_internal_includes(lechaton_kernels_dsa)
lechaton_cuda_target(lechaton_kernels_dsa)
target_link_libraries(lechaton_kernels_dsa PUBLIC
  lechaton_kernels_common
  CUDA::cudart
)
