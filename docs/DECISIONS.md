# Quyết định kiến trúc & quy trình (SkelGuard)

- **2026-12-13 | Lộ trình & nguyên tắc:** Theo `docs/PLAN.md` và `AGENTS.md` (phù hợp 1 người làm), giữ thêm 2 nguyên tắc bắt buộc từ `README.md` gốc: không nhận diện khuôn mặt và mọi cảnh báo phải có người duyệt.
- **2026-12-13 | Môi trường Windows:** Dùng Windows bản địa (VS 2022 Build Tools MSVC 19.44, `.venv` tại `skelguard/.venv`), không dùng WSL; luôn gọi `.venv\Scripts\python.exe -m pip` / `-m pytest`.
- **2026-12-13 | Tách repo Git:** Tách `skelguard/` thành repo riêng (`https://github.com/PhanHiune/skelguard`) để không dính `.venv/` của thư mục cha và giữ `.github/workflows/ci.yml` ở gốc repo.
- **2026-12-13 | Pose & Detector:** Dùng `RTMPose-s` (Apache-2.0, top-down, COCO-17) + `YOLOX-s` (Apache-2.0, COCO-only, có sẵn `.onnx` chính thức từ Megvii). **KHÔNG dùng Ultralytics** (giấy phép AGPL-3.0).
- **2026-12-13 | Hạn chế trọng số `body7`:** Giữ `rtmpose_s_body7_256x192.onnx` cho giai đoạn nghiên cứu; trọng số `body7` có hạn chế phi thương mại nên phải thay bằng checkpoint COCO-only hoặc tự huấn luyện trước khi phát hành thương mại.
- **2026-12-13 | Hành vi mục tiêu:** Tập trung 3 hành vi: (a) xâm nhập vùng cấm, (b) lảng vảng (`dwell time`), (c) ngã; chưa làm đánh nhau hay giật đồ.
- **2026-12-13 | CI & Test ảnh:** Cài `opencv-python-headless==5.1.0.95` trong cả 3 job CI (`windows-latest`, `ubuntu-latest`, `ubuntu-24.04-arm`), **không dùng** `pytest.importorskip` để `test_pose_prep` chạy thật trên mọi OS.
- **2026-12-13 | Video mẫu:** Video mẫu giữ cục bộ trong `data/`, không commit, không gửi đi đâu.
- **2026-12-18 | Demo CPU PERC:** Mặc định ONNX/ OpenCV dùng 4 intra-op threads; kết quả quét 20 khung cho thấy 4 thread nhanh hơn 1/8/12. `--detector-stride=3` là đường fast tùy chọn, `stride=1` giữ đường tham chiếu.
