# CIFAR-10 Training Examples

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/train_resnet.cpp")
    add_executable(train_resnet train_resnet.cpp)
    target_include_directories(train_resnet PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(train_resnet PRIVATE
        c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(PT_USE_CUDA)
        target_link_libraries(train_resnet PRIVATE aten_cuda)
        target_compile_definitions(train_resnet PRIVATE PT_USE_CUDA)
    endif()
    # NOTE: we deliberately do NOT define PT_USE_CUDNN on this target. The
    # aten_cuda library internally uses cuDNN for conv/bn/pool and exposes it
    # via plain at::cuda_ops::* (which fall back to cuDNN automatically). If
    # we add PT_USE_CUDNN here, Conv2d/BatchNorm2d/MaxPool2d pull in
    # aten/src/ATen/cudnn/CuDNNConvolution.h, which contains a couple of
    # unqualified IntArrayRef references that don't compile outside the
    # aten_cuda TU (pre-existing issue; kept as-is to avoid touching the
    # framework core in a training example).
    if(MSVC)
        target_link_options(train_resnet PRIVATE /STACK:10485760)
    endif()
endif()
