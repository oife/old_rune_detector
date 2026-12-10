#include <iostream>
#include <opencv2/opencv.hpp>
#include "tasks/auto_buff/buff_detector.hpp"
#include "HikCamera.hpp"


// 定义命令行参数格式字符串
// {名称 | 默认值 | 描述}
const char* keys =
    "{help h usage ? |      | 打印帮助信息 }"
    "{config c      | ../configs/sentry.yaml | 配置文件路径 (.yaml) }"
    "{input i       | ../assets/buff_frontier.mp4    | 输入源: 视频路径或摄像头索引 (默认0) }"
    "{save s        | false| 是否保存结果图像 }";

int main(int argc, char** argv)
{
    // 1. 初始化解析器
    cv::CommandLineParser parser(argc, argv, keys);
    parser.about("YOLO11-BUFF Inference Test Tool v1.0");

    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }

    // 2. 获取参数
    std::string config_path = parser.get<std::string>("config");
    std::string input_source = parser.get<std::string>("input");
    bool save_flag = parser.get<bool>("save");

    // 检查解析是否出错
    if (!parser.check()) {
        parser.printErrors();
        return -1;
    }

    // 3. 初始化检测器
    auto_buff::YOLO11_BUFF detector(config_path);
    std::cout << "Model loaded from: " << config_path << std::endl;

    // 4. 处理输入源 (判断是摄像头索引还是视频文件)
    cv::VideoCapture cap;
    if (isdigit(input_source[0]) && input_source.size() == 1) {
        //cap.open(std::stoi(input_source));
        HikCamera cam;
        cv::Mat frame;
        while(cam.getFrame(frame)){
            auto results = detector.get_multicandidateboxes(frame);
            cv::imshow("YOLO11-BUFF Detection", frame);
            char key = (char)cv::waitKey(1);
            if (key == 27 || key == 'q') break;
        }
    } else {
        cap.open(input_source);
    

    if (!cap.isOpened()) {
        std::cerr << "Error: Unable to open input source: " << input_source << std::endl;
        return -1;
    }

    // 5. 推理循环
    cv::Mat frame;
    bool is_pause = false;
    while (true) {
        if(!is_pause){
            cap.read(frame);
        if (frame.empty()) break;
            // 获取多目标检测结果 (函数内部包含基本绘图)
            auto results = detector.get_multicandidateboxes(frame);
            cv::imshow("YOLO11-BUFF Detection", frame);
        }

        if (save_flag) {
            cv::imwrite("../result/test_result.jpg", frame);
        }

        // 按 ESC 或 'q' 退出
        char key = (char)cv::waitKey(1);
        if (key == 27 || key == 'q') break;
        else if(key == 32) is_pause ^=1;
    }

    cap.release();
    }
    cv::destroyAllWindows();
    return 0;
}