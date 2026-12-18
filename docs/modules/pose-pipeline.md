# pose-pipeline

- Mục đích: demo pose YOLOX + RTMPose trên CPU, đo từng bước và cung cấp đường fast.
- Giao diện: `run_video.py --video --out --threads --max-frames --detector-stride --no-write`.
- Đã làm: `SKG-78 | thêm benchmark và fast stride | chưa commit`.
- Chưa làm: đo 1127 khung 3 lần, so khớp keypoint từng khung.
- Bẫy: 12 thread chậm trên máy hiện tại; dùng 4 thread làm mặc định.
- Phụ thuộc: `pose_prep.py`, ONNX Runtime CPU, YOLOX-s, RTMPose-s.
- Lệnh: `.\\.venv\\Scripts\\python.exe -m pytest -v`; CMake/ctest như STATE.
- Số liệu: 100 khung/4 thread/no-write: reference 991 ms p50/1.01 FPS; fast stride=3 112 ms p50/8.90 FPS.
