# Variational Autoencoder (VAE) on MNIST

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/train_vae.cpp")
    add_executable(train_vae train_vae.cpp)
    target_include_directories(train_vae PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(train_vae PRIVATE c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(PT_USE_CUDA)
        target_link_libraries(train_vae PRIVATE aten_cuda)
        target_compile_definitions(train_vae PRIVATE PT_USE_CUDA)
    endif()
    if(MSVC)
        target_link_options(train_vae PRIVATE /STACK:10485760)
    endif()
endif()
