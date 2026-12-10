#include <iostream>
#include <opencv2/opencv.hpp>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <array>
#include <cctype>
#include "tasks/auto_buff/buff_detector.hpp"
#include "tasks/auto_buff/buff_solver.hpp"
#include "HikCamera.hpp"

std::optional<auto_buff::PowerRune> build_powerrune_from_label(
    const std::string& label_path, const cv::Size& image_size)
{
    std::ifstream fin(label_path);
    if (!fin.is_open()) return std::nullopt;

    std::vector<cv::Point2f> fanblade_points;
    cv::Point2f r_center(0.0f, 0.0f);
    bool has_r_center = false;

    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::vector<float> values;
        float v = 0.0f;
        while (iss >> v) values.push_back(v);
        if (values.size() < 5) continue;

        const int class_id = static_cast<int>(std::lround(values[0]));
        const int keypoint_count = static_cast<int>((values.size() - 5) / 3);

        // Build fanblade points exactly in solver order: kpt[0], kpt[1], kpt[2], kpt[3], ...
        if (class_id == 1 && keypoint_count >= 8 && fanblade_points.empty()) {
            constexpr std::array<int, 8> solver_point_order = {0, 1, 2, 3, 4, 5, 6, 7};
            for (const int idx : solver_point_order) {
                const float x = values[5 + idx * 3] * static_cast<float>(image_size.width);
                const float y = values[5 + idx * 3 + 1] * static_cast<float>(image_size.height);
                fanblade_points.emplace_back(x, y);
            }
            continue;
        }

        // Some labels store rune center as a box-only line (no keypoints).
        if (!has_r_center && class_id == 3 && values.size() == 5) {
            r_center = cv::Point2f(
                values[1] * static_cast<float>(image_size.width),
                values[2] * static_cast<float>(image_size.height));
            has_r_center = true;
        }
    }

    if (fanblade_points.size() < 6) return std::nullopt;

    auto_buff::FanBlade fanblade(fanblade_points, fanblade_points[4], auto_buff::_light);
    std::vector<auto_buff::FanBlade> fanblades{fanblade};

    if (!has_r_center) {
        // Fallback used by detector when center annotation is unavailable.
        r_center = (fanblade_points[5] - fanblade_points[4]) * 1.4f + fanblade_points[4];
    }

    auto_buff::PowerRune power_rune(fanblades, r_center, std::nullopt);
    if (power_rune.is_unsolve()) return std::nullopt;
    return power_rune;
}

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

    // 3. 仅初始化求解器：目标由同名标签文件提供
    std::cout << "Model loaded from: " << config_path << std::endl;

    auto_buff::Buff_Detector detector(config_path);
    auto_buff::Solver solver(config_path);
    // 4. 处理输入源 (判断是摄像头索引还是视频文件)
    cv::VideoCapture cap;
    HikCamera cam;
    bool iscam = false;
    if (input_source.size() == 1 && std::isdigit(static_cast<unsigned char>(input_source[0]))) {
        //cap.open(std::stoi(input_source));
        
        iscam = true;
    } else {
        cap.open(input_source);
    

        if (!cap.isOpened()) {
            std::cerr << "Error: Unable to open input source: " << input_source << std::endl;
            return -1;
        }
    }
    // 5. 推理循环
    cv::Mat frame;

    std::string pattern = "../assets/image_new/images/*.png";
    std::vector<cv::String> fn;//file_names
    cv::glob(pattern, fn, false); // 获取所有文件名
    if (!iscam && fn.empty()) {
        std::cout << "提示: 未找到离线图片，转为视频流读取模式。" << std::endl;
    }

    int iter = 0;
    while (true) {
        std::string current_image_file;
        if (iscam) {
            bool ok = cam.getFrame(frame);
            if (!ok) {
                std::cerr << "HikCamera getFrame failed!" << std::endl;
                break;
            }
        } else if (iter < static_cast<int>(fn.size())) {
            current_image_file = fn[iter];
            frame = cv::imread(current_image_file);
            iter++;
        } else {
            if (!cap.read(frame)) break;
        }

        if (frame.empty()) break;

        if (!current_image_file.empty()) {
            // 仅离线图片模式依赖同名标签进行求解
            printf("file_name: %s\n", current_image_file.c_str());
            const std::filesystem::path image_path(current_image_file);
            const std::filesystem::path label_path =
                std::filesystem::path("../assets/image_new/labels") /
                (image_path.stem().string() + ".txt");

            auto_buff::YOLO11_BUFF testDector(config_path);
            testDector.get_multicandidateboxes(frame);  // 检测

            auto power_runes = build_powerrune_from_label(label_path.string(), frame.size());
            if (power_runes == std::nullopt) {
                std::cout << "未从标签构造目标: " << label_path.string() << std::endl;
            } else {
                solver.solve(power_runes);
                auto tvec = power_runes.value().tvec;
                auto rmat = power_runes.value().rmat;
                printf("tvec: %f, %f, %f,   ", tvec[0], tvec[1], tvec[2]);
                std::cout << "rmat: " << rmat << std::endl;
            }
        } else {
            // 相机/视频流模式走 detector + solver 在线链路
            auto power_runes = detector.detect_24(frame);
            if (power_runes == std::nullopt) {
                std::cout << "未检测到符" << std::endl;
            } else {
                solver.solve(power_runes);
                auto tvec = power_runes.value().tvec;
                auto rmat = power_runes.value().rmat;
                printf("tvec: %f, %f, %f,   ", tvec[0], tvec[1], tvec[2]);
                std::cout << "rmat: " << rmat << std::endl;
            }
        }

        cv::imshow("YOLO11-BUFF Detection", frame);

        if (save_flag) {
            cv::imwrite("../result/test_result.jpg", frame);
        }

        // 实时流使用非阻塞刷新；离线图片保持单步浏览
        const int wait_ms = (iscam || fn.empty()) ? 1 : 0;
        char key = (char)cv::waitKey(wait_ms);
        if (key == 27 || key == 'q') break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}