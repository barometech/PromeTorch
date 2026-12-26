#pragma once
// ============================================================================
// OpsApi.h — tensor operations are declared in X.h and defined in X-inl.h
// ============================================================================
// PT_PREBUILT_OPS (set by CMake for builds without an accelerator backend): the bodies are compiled
// once, into aten_cpu, and a program only parses declarations. Otherwise X.h includes X-inl.h and
// every operation is an inline function. A file that uses only a header still works both ways.
// ============================================================================

#if defined(PT_PREBUILT_OPS)
#define PT_OPS_API
#else
#define PT_OPS_API inline
#endif
