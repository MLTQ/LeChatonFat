add_library(lechaton_kernels_resid STATIC
  wide_residual.cu
)
lechaton_internal_includes(lechaton_kernels_resid)
lechaton_cuda_target(lechaton_kernels_resid)
target_link_libraries(lechaton_kernels_resid PUBLIC
  lechaton_kernels_common
  CUDA::cudart
)
