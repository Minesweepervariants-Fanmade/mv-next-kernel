# Bundled clingo-sys 0.7.2 clasp/mt/mutex.h references removed std::condition_variable::native_handle on MSVC.
set(CLASP_BUILD_WITH_THREADS OFF CACHE BOOL "Disable Clasp threading on MSVC" FORCE)
