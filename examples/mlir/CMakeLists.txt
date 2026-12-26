# MLIR text export self-test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_mlir_export.cpp")
    add_executable(test_mlir_export test_mlir_export.cpp)
    target_include_directories(test_mlir_export PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(test_mlir_export PRIVATE c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(MSVC)
        target_link_options(test_mlir_export PRIVATE /STACK:10485760)
    endif()
endif()
