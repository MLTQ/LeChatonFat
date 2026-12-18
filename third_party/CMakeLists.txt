# Repository-pinned third-party libraries (no configure-time downloads).

add_library(lechaton_nlohmann_json INTERFACE)
target_include_directories(lechaton_nlohmann_json SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
add_library(nlohmann_json::nlohmann_json ALIAS lechaton_nlohmann_json)

add_library(lechaton_httplib INTERFACE)
target_include_directories(lechaton_httplib SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/httplib)
target_link_libraries(lechaton_httplib INTERFACE Threads::Threads)
add_library(httplib::httplib ALIAS lechaton_httplib)

add_library(lechaton_utf8proc STATIC utf8proc/utf8proc.c)
target_include_directories(lechaton_utf8proc SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(lechaton_utf8proc PUBLIC UTF8PROC_STATIC)

add_library(lechaton_stb INTERFACE)
target_include_directories(lechaton_stb SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/stb)
