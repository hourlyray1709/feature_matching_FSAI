cmake_minimum_required(VERSION 3.28.3)

project(Feature_Test) 

find_package(OpenCV REQUIRED) 

include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(main main.cpp) 

target_link_libraries(main ${OpenCV_LIBS})
