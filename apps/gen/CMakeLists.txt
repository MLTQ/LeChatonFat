add_executable(lechaton-gen main.cpp)
lechaton_internal_includes(lechaton-gen)
target_link_libraries(lechaton-gen PRIVATE
  lechaton_model
  lechaton_text
  CUDA::cudart
)
