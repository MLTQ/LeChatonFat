add_library(lechaton_kernels_moe STATIC
  moe.cu
)
lechaton_internal_includes(lechaton_kernels_moe)
lechaton_cuda_target(lechaton_kernels_moe)
target_link_libraries(lechaton_kernels_moe PUBLIC
  lechaton_kernels_common
  lechaton_core
  CUDA::cudart
)
