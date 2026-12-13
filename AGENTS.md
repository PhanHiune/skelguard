# SkelGuard — quy tắc luôn áp dụng

Hệ thống phát hiện hành vi từ khung xương: lõi C++17 tự viết, Python để huấn luyện/đánh giá,
suy luận pose qua backend cắm rời (OpenVINO trước, ONNX Runtime sau).

## Đọc trước khi làm
1. `docs/STATE.md` — trạng thái hiện tại, tác vụ đang làm, ánh xạ `SKG-n`.
2. `.agents/skills/skelguard/SKILL.md` — quy trình thực hiện một tác vụ.
3. `docs/DECISIONS.md` — các quyết định đã chốt (không hỏi/tìm lại).
4. **Không** đọc toàn bộ `docs/PROGRESS.md` và `docs/PLAN.md` mỗi phiên: chỉ đọc mục của tác vụ hiện tại trong `docs/PLAN.md`, và chỉ vài mục cuối của `docs/PROGRESS.md` (hoặc tìm theo mã `SKG-n`).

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
## Quy tắc phiên làm việc
ĐẦU PHIÊN
- Chỉ đọc: docs/STATE.md, SKILL.md, DECISIONS.md, và mục của tác vụ hiện tại
  trong PLAN.md. Không quét cả repo, không đọc lại toàn bộ Notion.
- Từ Notion chỉ lấy đúng 1 task (cột Acceptance, Status). Không đọc cả trang.
- Tóm tắt trạng thái trong tối đa 5 dòng. Chỉ hỏi nếu bị chặn.

TRONG KHI LÀM
- Làm theo SKILL.md. Đầu tác vụ nêu checklist SKILL trong tối đa 5 dòng.
- Một tác vụ mỗi lần. Không làm trước việc của tác vụ sau.
- Dùng tìm kiếm/đọc có mục tiêu (grep, đọc theo dòng). Không dán lại nội dung
  file dài, không in log dài: chỉ đuôi log hoặc dòng lỗi.
- Không tìm lại thứ đã ghi trong DECISIONS.md. Muốn đổi quyết định thì hỏi.
- Không giải thích dài dòng, không lặp lại kế hoạch đã duyệt.
- Không bịa số liệu; chưa đo thì ghi "chưa đo".

CUỐI TÁC VỤ (bắt buộc, theo thứ tự)
1. Chạy bộ kiểm tra chuẩn (build, test, format) và ghi kết quả thật.
2. Cập nhật docs/STATE.md: chuyển tác vụ sang "Đã xong", đặt "Tiếp theo".
3. Thêm 1 mục vào PROGRESS.md (tối đa 5 dòng).
4. Thêm quyết định mới (nếu có) vào DECISIONS.md.
5. Commit với tiền tố "SKG-n: ..." và push.
6. Notion: đổi trạng thái task sang "Review" + 1 comment ngắn (link commit/CI,
   số liệu). KHÔNG đặt "Hoan thanh".
7. Báo cáo cho tôi tối đa 15 dòng: đã làm gì, số liệu, việc cần tôi quyết định.
   Sau đó DỪNG. Đề nghị tôi mở phiên mới cho tác vụ kế tiếp.

KHI BỊ LỆCH/LẠC
- Nếu thấy mình đang sửa file ngoài phạm vi tác vụ, dừng lại và hỏi.
- Nếu ngữ cảnh đã dài, tự cập nhật STATE.md ngay và đề nghị tôi mở phiên mới.