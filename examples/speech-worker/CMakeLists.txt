set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(TARGET crispasr-speech-worker)
add_executable(${TARGET} speech_worker.cpp)

include(DefaultTargetOptions)

target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(${TARGET} PRIVATE crispasr-lib ggml ggml-base ${CMAKE_THREAD_LIBS_INIT})

install(TARGETS ${TARGET} RUNTIME DESTINATION bin)
