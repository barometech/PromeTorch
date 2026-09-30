# PIR Training Examples

# PIR 250M Elbrus Training.
# POSIX-only: grad_sync.h (файловая синхронизация Local SGD) включает <unistd.h>,
# которого нет в MSVC — на Windows цель не создаём, иначе `cmake --build` (all)
# падает на C1083 (аудит A01, MSVC baseline 1fe1c4a).
if(WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/train_pir_elbrus.cpp")
    message(STATUS "examples/pir: train_pir_elbrus пропущен на Windows (POSIX-only: grad_sync.h/<unistd.h>)")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/train_pir_elbrus.cpp")
    add_executable(train_pir_elbrus train_pir_elbrus.cpp)
    target_include_directories(train_pir_elbrus PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(train_pir_elbrus PRIVATE c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(PT_USE_CUDA)
        target_link_libraries(train_pir_elbrus PRIVATE aten_cuda)
        target_compile_definitions(train_pir_elbrus PRIVATE PT_USE_CUDA)
    endif()
    if(MSVC)
        target_link_options(train_pir_elbrus PRIVATE /STACK:10485760)
    endif()
    # OpenMP for NUMA-aware parallelism on Elbrus
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(train_pir_elbrus PRIVATE OpenMP::OpenMP_CXX)
    endif()
    # POSIX shared memory for data-parallel gradient sync
    if(NOT MSVC)
        target_link_libraries(train_pir_elbrus PRIVATE rt pthread)
    endif()
endif()

# MLP Char Model (existing)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/train_mlp_char.cpp")
    add_executable(train_mlp_char train_mlp_char.cpp)
    target_include_directories(train_mlp_char PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(train_mlp_char PRIVATE c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(PT_USE_CUDA)
        target_link_libraries(train_mlp_char PRIVATE aten_cuda)
        target_compile_definitions(train_mlp_char PRIVATE PT_USE_CUDA)
    endif()
    if(MSVC)
        target_link_options(train_mlp_char PRIVATE /STACK:10485760)
    endif()
endif()
