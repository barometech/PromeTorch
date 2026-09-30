# Transformer Examples

add_executable(train_transformer train_transformer.cpp)
target_include_directories(train_transformer PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/aten/src
    ${PROJECT_SOURCE_DIR}/examples
)
target_link_libraries(train_transformer PRIVATE c10 aten torch_autograd torch_nn torch_optim)
if(PT_USE_CUDA)
    target_link_libraries(train_transformer PRIVATE aten_cuda)
    target_compile_definitions(train_transformer PRIVATE PT_USE_CUDA)
endif()

# TEST_PLAN §5.9 standalone verifier: TransformerEncoderLayer CUDA forward
if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_transformer_cuda_forward.cpp")
    add_executable(test_transformer_cuda_forward ${PROJECT_SOURCE_DIR}/tests/test_transformer_cuda_forward.cpp)
    target_include_directories(test_transformer_cuda_forward PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(test_transformer_cuda_forward PRIVATE c10 aten torch_autograd torch_nn torch_optim)
    if(PT_USE_CUDA)
        target_link_libraries(test_transformer_cuda_forward PRIVATE aten_cuda)
        target_compile_definitions(test_transformer_cuda_forward PRIVATE PT_USE_CUDA)
        # Forward-smoke под NoGradGuard (не training parity), нужен GPU. На CPU-сборке
        # бинарь печатает "Skipping" и выходит 0 — такой «PASS» в CTest был бы ложным,
        # поэтому в CTest регистрируется только при PT_USE_CUDA (метка cuda).
        if(PT_BUILD_TESTS)
            add_test(NAME cuda.test_transformer_cuda_forward COMMAND test_transformer_cuda_forward)
            set_tests_properties(cuda.test_transformer_cuda_forward PROPERTIES LABELS cuda)
        endif()
    endif()
endif()
