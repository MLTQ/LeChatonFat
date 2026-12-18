add_library(lechaton_text STATIC
  tokenizer.cpp
  chat_template.cpp
)
lechaton_internal_includes(lechaton_text)
target_link_libraries(lechaton_text PUBLIC
  lechaton_utf8proc
  nlohmann_json::nlohmann_json
)
