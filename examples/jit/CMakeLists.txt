# JIT compile + codegen self-test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_jit_compile.cpp")
    add_executable(test_jit_compile test_jit_compile.cpp)
    target_include_directories(test_jit_compile PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(test_jit_compile PRIVATE
        c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(UNIX AND NOT APPLE)
        # dlopen / dlsym
        target_link_libraries(test_jit_compile PRIVATE dl)
    endif()
    if(MSVC)
        target_link_options(test_jit_compile PRIVATE /STACK:10485760)
    endif()
endif()
