add_executable(lechaton-inspect main.cpp)
lechaton_internal_includes(lechaton-inspect)
target_link_libraries(lechaton-inspect PRIVATE
  lechaton_model
  CUDA::cudart
)
