# Mobile executor self-test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_mobile.cpp")
    add_executable(test_mobile test_mobile.cpp)
    target_include_directories(test_mobile PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(test_mobile PRIVATE c10 aten torch_autograd torch_nn torch_optim torch_data)
    if(MSVC)
        target_link_options(test_mobile PRIVATE /STACK:10485760)
    endif()
endif()
