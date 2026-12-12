# Bộ prompt cho Antigravity

## Cách dùng
- Mỗi prompt = một cuộc trò chuyện mới, một kết quả kiểm được, một commit.
- Luôn để agent nộp kế hoạch trước. Đọc, sửa, rồi trả lời "làm đi".
- Chỉ sang prompt kế khi test đã chạy và đạt. Tự chạy lại lệnh, đừng tin lời báo cáo.
- Tác vụ mã đã hỏng 2 lần: mở cuộc trò chuyện mới, đưa log lỗi và thu hẹp phạm vi.
- Cuối mỗi giai đoạn chạy prompt "Rà soát" trong một cuộc trò chuyện mới.

## Prompt mở đầu (chạy một lần)
> Đọc AGENTS.md, skill skelguard và docs/. Chưa sửa file nào. Tóm tắt trạng thái dự án, chạy các lệnh trong AGENTS.md trên máy tôi, báo lỗi môi trường nếu có và đề xuất cách sửa.

## Khuôn chung
> Dùng skill skelguard. Tác vụ [mã]: [việc].
> Phạm vi: chỉ [thư mục/file]. Không làm: [việc gần đó].
> Đạt khi: [tiêu chí đo được].
> Nộp kế hoạch và chờ tôi duyệt.

## Giai đoạn 1 — nền móng và demo thô
- **1.1** Đưa CI lên xanh trên Windows, Linux x86, Linux ARM. Đạt khi: cả 3 job qua.
- **1.2** Script `python/demo/run_video.py`: đọc video, chạy pose bằng mô hình ĐÃ CHỐT giấy phép, vẽ khung xương. Đạt khi: xuất được video kết quả.
- **1.3** Thêm vào demo: theo dõi bằng IoU tham lam (tạm) và một vùng cấm đa giác đọc từ JSON. Đạt khi: in sự kiện vào/ra vùng kèm thời gian.

## Giai đoạn 2 — hình học và theo dõi
- **2.1** Kalman filter box (tham chiếu + C++ + test). Đạt khi: lệch < 1e-5 qua 100 bước.
- **2.2** Hungarian cho ma trận chữ nhật, so với `scipy.optimize.linear_sum_assignment`. Đạt khi: tổng chi phí bằng nhau, kể cả ma trận rỗng.
- **2.3** Tracker kiểu ByteTrack bằng Python tham chiếu. Đạt khi: có số IDF1 trên MOT17.
- **2.4** Tracker C++. Đạt khi: IDF1 kém tối đa 1 điểm.
- **2.5** Google Benchmark cho IoU, Kalman, Hungarian. Đạt khi: có bảng thời gian; chưa tối ưu.

## Giai đoạn 3 — backend
- **3.1** Letterbox và giải mã đầu ra pose + NMS. Đạt khi: khớp tham chiếu trên tensor đã lưu.
- **3.2** `OpenVinoBackend` cài đặt IInferenceBackend, bật bằng tùy chọn CMake `SKELGUARD_OPENVINO`. Đạt khi: đầu ra khớp OpenVINO Python; build không có OpenVINO vẫn qua.
- **3.3** Đo FPS và độ trễ p50/p95 trên CPU và Arc, gồm cả tiền/hậu xử lý. Đạt khi: có bảng trong docs/RESULTS.md.

## Giai đoạn 4 — skeleton
- **4.1** Chuẩn hóa khung xương, xử lý khớp độ tin cậy thấp.
- **4.2** Vận tốc theo thời gian thực, góc khớp.
- **4.3** Ring buffer và cửa sổ thời gian theo từng track, EMA.
Đạt khi (mỗi tác vụ): khớp tham chiếu < 1e-5, có test cho khớp bị mất.

## Giai đoạn 5 — luật và hợp nhất
- **5.1** Vùng cấm, dwell time, quỹ đạo.
- **5.2** Hysteresis và thoát sớm.
- **5.3** Ghép đường ống C++ đầu-cuối, thay demo Python. Đạt khi: phát hiện đúng hành vi đã chốt trên video thật; ghi số cảnh báo đúng/sai.

## Giai đoạn 6 — tinynet
- **6.0** Huấn luyện mạng hành động 0,2–0,5M tham số trong PyTorch, chia tập theo người. Đạt khi: có mốc độ chính xác và file ONNX.
- **6.1** Nạp trọng số từ ONNX. **6.2** Temporal conv. **6.3** Graph conv. Mỗi lớp: test so với PyTorch < 1e-4.
- **6.4** Ghép cả mạng, so với ONNX Runtime về độ lệch và tốc độ. Sau đó mới xét SIMD.

## Giai đoạn 7–9
- **7.1** INT8 cho pose bằng NNCF. **7.2** INT8 cho tinynet. Đạt khi: bảng độ chính xác/tốc độ, mất tối đa 1 điểm.
- **8.1** Build Raspberry Pi. **8.2** Backend ONNX Runtime. **8.3** Test so đầu ra giữa các backend.
- **9.1** Script đánh giá tái lập được. **9.2** FAR/camera-giờ trên video liên tục tự thu. **9.3** Đo điện năng.

## Rà soát cuối giai đoạn
> Cuộc trò chuyện mới. Không sửa code. Đối chiếu code với tiêu chí giai đoạn [N] trong docs/PLAN.md. Tự chạy test. Liệt kê: tiêu chí chưa đạt, test còn thiếu, chỗ số liệu không có lệnh tái lập.

## Gỡ lỗi
> Lỗi: [dán log đầy đủ]. Lệnh đã chạy: [lệnh]. Tìm nguyên nhân gốc và giải thích trước khi sửa. Không nới ngưỡng test.
