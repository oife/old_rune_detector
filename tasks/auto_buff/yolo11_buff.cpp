#include "yolo11_buff.hpp"
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <algorithm>

const double ConfidenceThreshold = 0.4f;
const double IouThreshold = 0.4f;
const int NUM_POINTS = 8; // 扇叶的8个关键点

namespace auto_buff
{
YOLO11_BUFF::YOLO11_BUFF(const std::string & config)
    : env(ORT_LOGGING_LEVEL_WARNING, "YOLO11"),
      memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      input_size(cv::Size(640, 640))
{
    auto yaml = YAML::LoadFile(config);
    std::string model_path = yaml["model"].as<std::string>();

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(2);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
    std::wstring w_model_path(model_path.begin(), model_path.end());
    session = std::make_unique<Ort::Session>(env, w_model_path.c_str(), session_options);
#else
    session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);
#endif
}

std::vector<YOLO11_BUFF::Object> YOLO11_BUFF::inference(cv::Mat & image)
{
    if (image.empty()) return {};//可删

    // --- 1. 手动 Letterbox 预处理 ---
    int img_w = image.cols;
    int img_h = image.rows;
    float r = std::min(640.0f / img_w, 640.0f / img_h);
    int unpad_w = static_cast<int>(img_w * r);
    int unpad_h = static_cast<int>(img_h * r);
    
    cv::Mat re;
    cv::resize(image, re, cv::Size(unpad_w, unpad_h));
    
    float pad_w = (640.0f - unpad_w) / 2.0f;
    float pad_h = (640.0f - unpad_h) / 2.0f;
    
    cv::Mat canvas(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    re.copyTo(canvas(cv::Rect(static_cast<int>(pad_w), static_cast<int>(pad_h), unpad_w, unpad_h)));

    cv::Mat blob;
    cv::dnn::blobFromImage(canvas, blob, 1 / 255.0, cv::Size(640, 640), cv::Scalar(0, 0, 0), true, false);

    // --- 2. ONNX Runtime 推理 ---
    std::vector<int64_t> input_shape = {1, 3, 640, 640};
    auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, (float*)blob.data, blob.total(), input_shape.data(), input_shape.size());
    const char* input_names[] = {"images"};
    const char* output_names[] = {"output0"};
    auto output_tensors = session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    
    // --- 3. 解析输出 [1, 32, 8400] ---
    float* data = output_tensors[0].GetTensorMutableData<float>();
    auto shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    cv::Mat output = cv::Mat(shape[1], shape[2], CV_32F, data).t(); // 转置为 [8400, 32]

    std::vector<cv::Rect> boxes;
    std::vector<float> confs;
    std::vector<int> class_ids;
    std::vector<std::vector<cv::Point2f>> kpts_list;

    for (int i = 0; i < output.rows; ++i) {
        float* row_ptr = output.ptr<float>(i); 
        float* class_scores = row_ptr + 4; // 类别从索引4开始
        
        auto max_ptr = std::max_element(class_scores, class_scores + 4); // 假设有4类
        float score = *max_ptr;

        if (score > ConfidenceThreshold) {
            int cls = static_cast<int>(std::distance(class_scores, max_ptr));

            // 还原框坐标
            float cx = row_ptr[0];
            float cy = row_ptr[1];
            float w  = row_ptr[2];
            float h  = row_ptr[3];

            int left = static_cast<int>((cx - 0.5f * w - pad_w) / r);
            int top  = static_cast<int>((cy - 0.5f * h - pad_h) / r);
            int width = static_cast<int>(w / r);
            int height = static_cast<int>(h / r);

            // 还原关键点坐标
            std::vector<cv::Point2f> kpts;
            for (int j = 0; j < NUM_POINTS; ++j) {
                float kx = (row_ptr[8 + j * 3] - pad_w) / r;
                float ky = (row_ptr[8 + j * 3 + 1] - pad_h) / r;
                kpts.push_back(cv::Point2f(kx, ky));
            }

            boxes.push_back(cv::Rect(left, top, width, height));
            confs.push_back(score);
            class_ids.push_back(cls);
            kpts_list.push_back(kpts);
        }
    }

    // --- 4. NMS 过滤 ---
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confs, ConfidenceThreshold, IouThreshold, indices);

    std::vector<Object> results;
    for (int idx : indices) {
        Object obj;
        obj.rect = boxes[idx];
        obj.prob = confs[idx];
        obj.class_id = class_ids[idx];
        obj.kpt = kpts_list[idx];
        results.push_back(obj);
    }
    return results;
}

std::vector<YOLO11_BUFF::Object> YOLO11_BUFF::get_multicandidateboxes(cv::Mat & image)
{
    auto results = inference(image);
    
    // 颜色表：蓝、绿、红、黄
    std::vector<cv::Scalar> colors = {
        cv::Scalar(255, 0, 0), cv::Scalar(0, 255, 0), 
        cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 255)
    };

    for (const auto& obj : results) {
        cv::Scalar color = colors[obj.class_id % colors.size()];
        
        // 绘制矩形框
        cv::rectangle(image, obj.rect, color, 2);
        
        // 绘制类别文字
        std::string id_text = "ID: " + std::to_string(obj.class_id);
        std::string prob_text = "CONF: " + std::to_string(obj.prob).substr(0, 4);
        
        cv::putText(image, id_text, cv::Point(obj.rect.x, obj.rect.y - 25), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
        cv::putText(image, prob_text, cv::Point(obj.rect.x, obj.rect.y - 5), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1); // 概率用细一点的线
            
        // 绘制关键点
        // for (const auto& pt : obj.kpt) {
        //     cv::circle(image, pt, 3, color, -1);
        // }
        for (size_t i = 0; i < obj.kpt.size(); ++i) {
        cv::circle(image, obj.kpt[i], 3, color, -1);
        cv::putText(image, std::to_string(i), obj.kpt[i], 0, 0.5, color, 1);
        } 
    }
    return results;
}

std::vector<YOLO11_BUFF::Object> YOLO11_BUFF::get_onecandidatebox(cv::Mat & image)
{
    const int64 start = cv::getTickCount();
    auto all_objects = inference(image);
    if (all_objects.empty()) return {};

    // 选出置信度最高的
    auto max_it = std::max_element(all_objects.begin(), all_objects.end(), 
        [](const Object& a, const Object& b) { return a.prob < b.prob; });

    std::vector<Object> one_result = { *max_it };
    const auto& obj = one_result[0];

    // 绘制最高分目标的详细信息（白色框）
    // cv::rectangle(image, obj.rect, cv::Scalar(255, 255, 255), 2);
    // for (size_t i = 0; i < obj.kpt.size(); ++i) {
    //     cv::circle(image, obj.kpt[i], 4, cv::Scalar(0, 255, 255), -1);
    //     cv::putText(image, std::to_string(i), obj.kpt[i], 0, 0.5, cv::Scalar(0, 255, 0), 1);
    // } 
    //@oife 

    float t = (cv::getTickCount() - start) / static_cast<float>(cv::getTickFrequency());
    cv::putText(image, cv::format("FPS: %.2f", 1.0 / t), cv::Point(20, 40), 0, 1.0, cv::Scalar(255, 0, 0), 2);

    return one_result;
}

void YOLO11_BUFF::save(const std::string & programName, const cv::Mat & image)
{
    const std::filesystem::path saveDir = "../result/";
    if (!std::filesystem::exists(saveDir)) std::filesystem::create_directories(saveDir);
    cv::imwrite((saveDir / (programName + ".jpg")).string(), image);
}

} // namespace auto_buff