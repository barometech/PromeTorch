# NM Card Mini MNIST Example

add_executable(train_mnist_nmcard train_mnist_nmcard.cpp)
target_include_directories(train_mnist_nmcard PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/aten/src
)
target_link_libraries(train_mnist_nmcard PRIVATE c10 aten torch_autograd torch_nn torch_optim torch_data)
if(MSVC)
    target_link_options(train_mnist_nmcard PRIVATE /STACK:10485760)
endif()
