cmake_minimum_required(VERSION 3.10)
project(yolo11_buff_test)

# 1. 查找依赖库
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(fmt REQUIRED)

# 2. 设置 ONNX Runtime 路径
set(ONNXRUNTIME_DIR "/home/oife/AI/onnx_runtime/onnxruntime-linux-x64-1.23.2")
set(ONNXRUNTIME_INCLUDE_DIRS "${ONNXRUNTIME_DIR}/include")

# 查找库文件（保持你原来的逻辑，但增加显式链接）
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_DIR}/lib"
    NO_DEFAULT_PATH
)

# 3. 核心修复：将所有头文件目录加入编译器的搜索列表
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}         # 解决 Eigen 报错
    ${ONNXRUNTIME_INCLUDE_DIRS}    # 解决 onnxruntime_cxx_api.h 报错
    /opt/MVS/include               # 海康相机
)

# 4. 库文件目录
link_directories(/opt/MVS/lib/64)

# 5. 添加可执行文件
add_executable(${PROJECT_NAME} 
    main.cpp 
    tasks/auto_buff/yolo11_buff.cpp
    tasks/auto_buff/buff_detector.cpp
    tasks/auto_buff/buff_type.cpp
    #tools/exiter/exiter.cpp
    tools/logger/logger.cpp
    tools/img_tools/img_tools.cpp
)

file(GLOB_RECURSE ALL_TOOL_SRCS "tools/*.cpp")
file(GLOB_RECURSE ALL_TASK_SRCS "tasks/auto_buff/*.cpp")
list(REMOVE_ITEM ALL_TASK_SRCS 
    "${CMAKE_CURRENT_SOURCE_DIR}/tasks/auto_buff/buff_aimer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tasks/auto_buff/buff_detector-cyEdition.cpp")

# 2. 将这些自动找到的文件和你的测试主程序一起编译
add_executable(buff_test 
    buff_test.cpp 
    ${ALL_TOOL_SRCS} 
    ${ALL_TASK_SRCS}
)

# 6. 链接库
target_link_libraries(${PROJECT_NAME}
    ${OpenCV_LIBS}
    yaml-cpp
    fmt::fmt
    ${ONNXRUNTIME_LIBRARY}  # 使用查找到的全路径库文件，比只写 "onnxruntime" 更稳妥
    MvCameraControl         # 如果用到海康相机，通常需要链接这个
    Eigen3::Eigen           # 现代 CMake 推荐写法
)

target_link_libraries(buff_test
    ${OpenCV_LIBS}
    yaml-cpp
    fmt::fmt
    ${ONNXRUNTIME_LIBRARY}  # 使用查找到的全路径库文件，比只写 "onnxruntime" 更稳妥
    MvCameraControl         # 如果用到海康相机，通常需要链接这个
    Eigen3::Eigen           # 现代 CMake 推荐写法
)