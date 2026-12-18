add_executable(lechaton-serve main.cpp)
lechaton_internal_includes(lechaton-serve)
target_link_libraries(lechaton-serve PRIVATE
  lechaton_model
  lechaton_text
  httplib::httplib
  nlohmann_json::nlohmann_json
  CUDA::cudart
)
