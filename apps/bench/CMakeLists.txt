add_executable(lechaton-bench main.cu)
lechaton_internal_includes(lechaton-bench)
lechaton_cuda_target(lechaton-bench)
target_link_libraries(lechaton-bench PRIVATE
  lechaton_model
  CUDA::cudart
)
