#ifndef AUTO_BUFF__YOLO11_BUFF_HPP
#define AUTO_BUFF__YOLO11_BUFF_HPP

#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <vector>
#include <string>
#include <memory>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h> 

#include "tools/logger/logger.hpp"

namespace auto_buff
{
const std::vector<std::string> class_names = {"buff", "r"};

class YOLO11_BUFF
{
public:
    struct Object
    {
        cv::Rect_<float> rect;
        int class_id;
        float prob;
        std::vector<cv::Point2f> kpt;
    };

    YOLO11_BUFF(const std::string & config);

    // 获取多个框（内部调用 inference + NMS）
    std::vector<Object> get_multicandidateboxes(cv::Mat & image);

    // 寻找置信度最高的框
    std::vector<Object> get_onecandidatebox(cv::Mat & image);

private:
    /**
     * @brief 核心推理逻辑：包含预处理、网络运行、结果解析
     */
    std::vector<Object> inference(cv::Mat & image);

    // --- ONNX Runtime 组件 ---
    Ort::Env env;
    std::unique_ptr<Ort::Session> session;
    // 注意：在构造函数初始化列表里初始化
    Ort::MemoryInfo memory_info; 

    // --- 模型与推理参数 ---
    const cv::Size input_size = {640, 640};
    //const int NUM_POINTS = 5;    
    const int NUM_POINTS = 8;   // 根据你的模型调整：如果是buff通常是5个点
    const int NUM_CLASSES = 1;     // 通常 buff 只有一个类
    const float CONF_THRESHOLD = 0.5f;
    const float NMS_THRESHOLD = 0.4f;

    // --- 辅助函数 ---
    // 将图像保存为 "../result/${programName}.jpg"
    void save(const std::string & programName, const cv::Mat & image);

    // 如果后续还需要手动转换逻辑，可以保留此函数，但现在的推理建议用 cv::dnn::blobFromImage
    void convert(const cv::Mat & input, cv::Mat & output, const bool normalize, const bool exchangeRB) const;
};
}  // namespace auto_buff

#endif // AUTO_BUFF__YOLO11_BUFF_HPP