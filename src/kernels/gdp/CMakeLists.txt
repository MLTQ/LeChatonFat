add_library(lechaton_kernels_gdp STATIC
  gdp.cu
)
lechaton_internal_includes(lechaton_kernels_gdp)
lechaton_cuda_target(lechaton_kernels_gdp)
target_link_libraries(lechaton_kernels_gdp PUBLIC
  lechaton_kernels_common
  CUDA::cudart
)
