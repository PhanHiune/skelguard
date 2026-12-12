# Kế hoạch (tóm tắt)

Làm một mình, giả định ~20 giờ/tuần, máy i5-12450HX + Arc A530M 4GB + RAM 16GB.

| GĐ | Thời gian | Nội dung | Đạt khi |
| --- | --- | --- | --- |
| 1 | 14/12/2026 – 3/1/2027 | Repo, CMake, CI (x86, ARM), demo Python pose + theo dõi + vùng cấm | `import skelguard` chạy; demo chạy trên 1 video |
| 2 | 4/1 – 24/1 | IoU, Kalman, Hungarian, tracker kiểu ByteTrack | < 1e-5; IDF1 MOT17 kém tối đa 1 điểm |
| 3 | 25/1 – 21/2 (gồm Tết) | IInferenceBackend, OpenVINO chạy pose | Bảng FPS/độ trễ CPU và Arc; chốt FPS mục tiêu |
| 4 | 22/2 – 14/3 | Chuẩn hóa, vận tốc, góc khớp, cửa sổ, EMA | Từng đặc trưng khớp tham chiếu |
| 5 | 15/3 – 28/3 | Vùng cấm, dwell time, hysteresis, thoát sớm | Demo C++ phát hiện đúng trên video thật |
| 6 | 29/3 – 25/4 | tinynet: graph conv + temporal conv, nạp ONNX | Lệch PyTorch < 1e-4 |
| 7 | 26/4 – 9/5 | INT8 (NNCF cho pose, tự viết cho tinynet) | Bảng độ chính xác/tốc độ; mất tối đa 1 điểm |
| 8 | 10/5 – 30/5 | Linux, Raspberry Pi, ONNX Runtime | Chạy trên 2–3 thiết bị |
| 9 | 31/5 – 27/6 | ARAL (hoặc NTU RGB+D 120), FAR/camera-giờ, điện năng | Số liệu tái lập được |

Phụ thuộc đã định: OpenVINO 2026.5.0, nanobind, scikit-build-core, GoogleTest. vcpkg chỉ thêm khi
cần thư viện C++ hệ thống (ví dụ Eigen). PyTorch XPU trên Arc A-Series: tắt GradScaler (không có FP64 gốc).
