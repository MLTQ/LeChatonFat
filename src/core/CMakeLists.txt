add_library(lechaton_core STATIC
  safetensors.cpp
  manifest.cpp
)
lechaton_internal_includes(lechaton_core)
target_link_libraries(lechaton_core PUBLIC
  nlohmann_json::nlohmann_json
  CUDA::cudart
)
