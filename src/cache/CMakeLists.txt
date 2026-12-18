add_library(lechaton_cache STATIC
  io_uring_store.cpp
  expert_cache.cpp
)
lechaton_internal_includes(lechaton_cache)
target_link_libraries(lechaton_cache PUBLIC
  lechaton_core
  lechaton_liburing
  Threads::Threads
  CUDA::cudart
)
