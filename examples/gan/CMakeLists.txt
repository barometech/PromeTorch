# GAN Training Example (DCGAN on MNIST)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/train_gan.cpp")
    add_executable(train_gan train_gan.cpp)
    target_include_directories(train_gan PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(train_gan PRIVATE c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(PT_USE_CUDA)
        target_link_libraries(train_gan PRIVATE aten_cuda)
        target_compile_definitions(train_gan PRIVATE PT_USE_CUDA)
    endif()
    if(MSVC)
        target_link_options(train_gan PRIVATE /STACK:10485760)
    endif()
endif()
