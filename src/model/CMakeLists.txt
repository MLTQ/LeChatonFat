add_library(lechaton_model STATIC
  budget.cpp
  spine_weights.cu
  tap_stream.cpp
  runtime.cu
)
lechaton_internal_includes(lechaton_model)
lechaton_cuda_target(lechaton_model)
target_link_libraries(lechaton_model PUBLIC
  lechaton_core
  lechaton_cache
  lechaton_text
  lechaton_kernels
  CUDA::cudart
  CUDA::cublas
)
