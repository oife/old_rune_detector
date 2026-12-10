#pragma once
#include <opencv2/opencv.hpp>
#include <cstring>
#include "MvCameraControl.h"

class HikCamera {
public:
    HikCamera() {
        // 1. 枚举并创建句柄
        MV_CC_EnumDevices(MV_USB_DEVICE | MV_GIGE_DEVICE, &stDeviceList);
        if (stDeviceList.nDeviceNum == 0) {
            printf("No Camera Found!\n");
            return;
        }
        MV_CC_CreateHandle(&handle, stDeviceList.pDeviceInfo[0]);
        MV_CC_OpenDevice(handle);

        // 2. 尝试设置 BGR8 (即使失败也没关系，我们在 getFrame 里转换)
        MV_CC_SetEnumValue(handle, "PixelFormat", 0x02100006); 

        // 3. 开始抓图
        MV_CC_StartGrabbing(handle);
    }

    ~HikCamera() {
        if (handle) {
            MV_CC_StopGrabbing(handle);
            MV_CC_CloseDevice(handle);
            MV_CC_DestroyHandle(handle);
        }
    }

    bool getFrame(cv::Mat& frame) {
        MV_FRAME_OUT stOutFrame;
        memset(&stOutFrame, 0, sizeof(MV_FRAME_OUT));

        int ret = MV_CC_GetImageBuffer(handle, &stOutFrame, 1000);
        if (ret == MV_OK) {
            // 如果已经是 BGR8 格式，直接复制
            if (stOutFrame.stFrameInfo.enPixelType == PixelType_Gvsp_BGR8_Packed) {
                frame = cv::Mat(stOutFrame.stFrameInfo.nHeight, 
                                stOutFrame.stFrameInfo.nWidth, 
                                CV_8UC3, stOutFrame.pBufAddr).clone();
            } 
            // 如果是其他格式（如 Bayer），调用 SDK 转换
            else {
                MV_CC_PIXEL_CONVERT_PARAM stConvertParam = {0};
                stConvertParam.nWidth = stOutFrame.stFrameInfo.nWidth;
                stConvertParam.nHeight = stOutFrame.stFrameInfo.nHeight;
                stConvertParam.pSrcData = stOutFrame.pBufAddr;
                stConvertParam.nSrcDataLen = stOutFrame.stFrameInfo.nFrameLen;
                stConvertParam.enSrcPixelType = stOutFrame.stFrameInfo.enPixelType; // 当前格式
                stConvertParam.enDstPixelType = PixelType_Gvsp_BGR8_Packed;      // 目标格式
                
                // 准备转换后的数据容器
                frame.create(stOutFrame.stFrameInfo.nHeight, stOutFrame.stFrameInfo.nWidth, CV_8UC3);
                stConvertParam.pDstBuffer = frame.data;
                stConvertParam.nDstBufferSize = frame.rows * frame.cols * 3;

                MV_CC_ConvertPixelType(handle, &stConvertParam);
            }

            MV_CC_FreeImageBuffer(handle, &stOutFrame);
            return true;
        }
        return false;
    }

private:
    void* handle = nullptr;
    MV_CC_DEVICE_INFO_LIST stDeviceList;
};