cmake_minimum_required(VERSION 3.16)
project(classify_panel LANGUAGES CXX)

find_package(armor27 CONFIG REQUIRED COMPONENTS classifier)
find_package(OpenCV 4 REQUIRED COMPONENTS imgcodecs)
add_executable(classify_panel main.cpp)
target_link_libraries(classify_panel PRIVATE armor27::classifier opencv_imgcodecs)
