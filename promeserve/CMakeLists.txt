# PromeServe — HTTP inference server

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
    add_executable(promeserve main.cpp)
    target_include_directories(promeserve PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(promeserve PRIVATE c10 aten torch_autograd)
    option(PT_DEBUG_HTTP "Verbose HTTP logging in promeserve" OFF)
    if(PT_DEBUG_HTTP)
        target_compile_definitions(promeserve PRIVATE PT_DEBUG_HTTP)
    endif()

    # Windows sockets
    if(WIN32)
        target_link_libraries(promeserve PRIVATE ws2_32)
    endif()

    # CUDA support
    if(PT_USE_CUDA)
        target_link_libraries(promeserve PRIVATE aten_cuda)
        target_compile_definitions(promeserve PRIVATE PT_USE_CUDA)
    endif()

    # Large stack for deep model inference
    if(MSVC)
        target_link_options(promeserve PRIVATE /STACK:67108864)
    endif()

    # OpenMP if available
    if(OpenMP_CXX_FOUND)
        target_link_libraries(promeserve PRIVATE OpenMP::OpenMP_CXX)
    endif()

    # Web UI рядом с бинарём в build-дереве (<bin>/web): сервер ищет ассеты
    # относительно своего исполняемого файла (promeserve/web_assets.h), так что
    # собранный promeserve отдаёт UI из любого текущего каталога.
    set(_PS_WEB_ASSETS index.html mcp.js)
    set(_PS_WEB_SRC "")
    foreach(_a ${_PS_WEB_ASSETS})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/web/${_a}")
            list(APPEND _PS_WEB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/web/${_a}")
        endif()
    endforeach()
    if(_PS_WEB_SRC)
        add_custom_command(TARGET promeserve POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:promeserve>/web"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_PS_WEB_SRC} "$<TARGET_FILE_DIR:promeserve>/web/"
            VERBATIM)
    endif()

    # Install rules — для "скачал и запустил" release asset (бинарь + web UI).
    # release.yml пакует этот компонент (`cmake --install --component promeserve`).
    # Layout: bin/promeserve, lib/libc10.so (при shared-сборке), share/promeserve/web/
    # (index.html, mcp.js), share/doc/promeserve/ (LICENSE, NOTICE, THIRD_PARTY_NOTICES).
    # До аудита A01 (R19/E29) в компонент не входила libc10.so, а RUNPATH
    # установленного бинаря был пустым — распакованный архив не запускался
    # ("libc10.so: cannot open shared object file").
    option(PT_INSTALL_PROMESERVE "Install promeserve binary + web UI" ON)
    if(PT_INSTALL_PROMESERVE)
        install(TARGETS promeserve
                RUNTIME DESTINATION bin
                COMPONENT promeserve)
        if(PT_BUILD_SHARED_LIBS)
            # Разделяемые библиотеки, от которых зависит бинарь, — в тот же компонент.
            set(_PS_SHARED_DEPS c10)
            if(PT_USE_CUDA OR PT_USE_ROCM)
                list(APPEND _PS_SHARED_DEPS aten_cuda)
            endif()
            foreach(_dep ${_PS_SHARED_DEPS})
                if(WIN32)
                    # DLL рядом с .exe — стандартный путь поиска Windows.
                    install(FILES "$<TARGET_FILE:${_dep}>" DESTINATION bin COMPONENT promeserve)
                else()
                    install(FILES "$<TARGET_FILE:${_dep}>" DESTINATION lib COMPONENT promeserve)
                endif()
            endforeach()
            if(APPLE)
                set_target_properties(promeserve PROPERTIES INSTALL_RPATH "@loader_path/../lib")
            elseif(UNIX)
                set_target_properties(promeserve PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
            endif()
        endif()
        if(_PS_WEB_SRC)
            install(FILES ${_PS_WEB_SRC}
                    DESTINATION share/promeserve/web
                    COMPONENT promeserve)
        endif()
        foreach(_doc LICENSE NOTICE THIRD_PARTY_NOTICES.md)
            if(EXISTS "${PROJECT_SOURCE_DIR}/${_doc}")
                install(FILES "${PROJECT_SOURCE_DIR}/${_doc}"
                        DESTINATION share/doc/promeserve
                        COMPONENT promeserve)
            endif()
        endforeach()
    endif()
endif()
