# Giấy phép mã nguồn, trọng số và dữ liệu huấn luyện (SkelGuard)

> Nguyên tắc: Không dùng `ultralytics` (AGPL-3.0). Không dùng nhận diện khuôn mặt. Không commit trọng số (`models/*.onnx`) hay video (`data/*`) lên Git.

## 1. Lựa chọn bộ phát hiện người (Person Detector)
- **Lựa chọn:** `yolox_s.onnx` (`Megvii-BaseDetection/YOLOX`, release `0.1.1rc0`).
- **Lý do (1 dòng):** Có sẵn file `.onnx` chính thức từ Megvii, mã nguồn Apache-2.0, huấn luyện **chỉ trên COCO** (tránh được điều khoản phi thương mại/hạn chế của `humanart` trên một số bản detector khác).

## 2. Trọng số ONNX đã tải vào `models/`

| Thành phần | File cục bộ | Kích thước (bytes) | SHA256 | URL chính thức |
|---|---|---|---|---|
| **Person Detector** (`YOLOX-s`) | `models/yolox_s.onnx` | `35858002` | `C5C2D13E59AE883E6AF3B45DAEA64AF4833A4951C92D116EC270D9DDBE998063` | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx |
| **Pose Estimator** (`RTMPose-s`, COCO-17, `256x192`) | `models/rtmpose_s_body7_256x192.onnx` *(trích xuất `end2end.onnx`)* | `21890172` | `9AEB635B83F86AEA45CF45D85798F7EBA1A162DE8E0D721C44E54FE5EEBAF47D` | https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip |

## 3. Giấy phép mã nguồn & điều khoản dataset huấn luyện

### A. `YOLOX-s` (`yolox_s.onnx`)
- **Giấy phép mã nguồn:** Apache-2.0 (`Megvii-BaseDetection/YOLOX`).
- **Dataset huấn luyện:** Chỉ **COCO** (`COCO train2017`, 80 lớp).
- **Điều khoản & hạn chế:** Chú thích COCO theo **CC BY 4.0**; ảnh gốc tuân theo **Flickr Terms of Use**. Không chứa dataset phi thương mại; sạch nhất cho sử dụng nghiên cứu và triển khai thử nghiệm.

### B. `RTMPose-s` (`rtmpose_s_body7_256x192.onnx`)
- **Giấy phép mã nguồn:** Apache-2.0 (`open-mmlab/mmpose`).
- **Lý do dùng bản `body7`:** Trên kênh `onnx_sdk` chính thức của OpenMMLab (`download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/`), các gói `.onnx` dựng sẵn cho COCO-17 đều là bản `body7` (bản chỉ train trên COCO chỉ có checkpoint `.pth` PyTorch, không có `.onnx` dựng sẵn).
- **Dataset huấn luyện (`body7`):** Hỗn hợp 7 dataset ánh xạ về 17 khớp COCO:
  1. **COCO** (CC BY 4.0 cho chú thích; Flickr Terms cho ảnh)
  2. **MPII Human Pose** (Simplified BSD / chủ yếu học thuật; hạn chế thương mại tùy phần dữ liệu gốc)
  3. **CrowdPose** (học thuật / phi thương mại theo điều khoản phát hành bộ dữ liệu)
  4. **AI Challenger (AIC)** (điều khoản cuộc thi / phi thương mại)
  5. **PoseTrack18** (chú thích CC BY / ảnh & video có điều khoản học thuật)
  6. **Halpe** (điều khoản nghiên cứu / phi thương mại cho dữ liệu người)
  7. **sub-JHMDB** (học thuật / nghiên cứu)
- **Hạn chế cần lưu ý:** Trọng số pose `body7` có hạn chế phi thương mại; cần thay bằng checkpoint COCO-only hoặc tự huấn luyện trước khi phát hành thương mại. Do trọng số `body7` được huấn luyện kết hợp trên các dataset có điều khoản nghiên cứu / phi thương mại (như AIC, MPII, CrowdPose, Halpe), trọng số này phù hợp cho nghiên cứu, học tập và thử nghiệm nội bộ.

## 4. Thư viện Python cho demo (`requirements.txt`)
- `numpy==2.2.6` — BSD-3-Clause
- `opencv-python==5.1.0.95` — Apache-2.0 (OpenCV Python wrapper)
- `onnxruntime==1.23.2` — MIT
- `pytest==9.2.0` — MIT
*(Chưa cài `openvino` ở Tác vụ 1.2.)*
