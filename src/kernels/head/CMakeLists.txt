add_library(lechaton_kernels_head STATIC
  head.cu
)
lechaton_internal_includes(lechaton_kernels_head)
lechaton_cuda_target(lechaton_kernels_head)
target_link_libraries(lechaton_kernels_head PUBLIC
  lechaton_kernels_common
  CUDA::cudart
)
