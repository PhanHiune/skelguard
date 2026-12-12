# SkelGuard — quy tắc luôn áp dụng

Hệ thống phát hiện hành vi từ khung xương: lõi C++17 tự viết, Python để huấn luyện/đánh giá,
suy luận pose qua backend cắm rời (OpenVINO trước, ONNX Runtime sau).

## Đọc trước khi làm
1. `.agents/skills/skelguard/SKILL.md` — quy trình thực hiện một tác vụ.
2. `docs/PROGRESS.md` — đang ở giai đoạn nào, quyết định nào còn treo.
3. `docs/PLAN.md` — phạm vi và tiêu chí đạt.

## Quy tắc cứng
- Viết bản tham chiếu Python (`python/skelguard/reference/`) trước, C++ sau, rồi test so sánh.
- Không tự viết kernel GPU. Không tự viết mô hình pose hay tracker deep learning nặng.
- C++17. Header công khai trong `cpp/include/skelguard/` không lộ kiểu của OpenVINO/ONNX Runtime.
- Không tối ưu hay viết SIMD khi chưa có số đo.
- Không thêm phụ thuộc mới khi chưa hỏi. Không thêm `ultralytics` khi giấy phép chưa được chốt.
- Không commit video, dữ liệu, trọng số (`data/`, `models/`).
- Không sửa ngưỡng test hoặc xóa test để cho qua. Báo lại sai khác.
- Không tự bịa số liệu FPS, độ chính xác. Chỉ ghi số đã chạy ra, kèm lệnh.
- Không nhận diện khuôn mặt hay định danh cá nhân; chỉ gắn nhãn hành vi.
- Cảnh báo phải có người duyệt.

## Lệnh
```
pip install -e ".[dev]"
pytest
cmake -S . -B build/cpp -DSKELGUARD_TESTS=ON -DSKELGUARD_PYTHON=OFF
cmake --build build/cpp --config Release
ctest --test-dir build/cpp -C Release --output-on-failure
```
