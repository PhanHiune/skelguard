---
name: skelguard
description: Quy trình làm việc cho dự án SkelGuard (C++17 + Python, phát hiện hành vi từ khung xương). Dùng khi thêm hoặc sửa module C++, binding Python, bản tham chiếu, test, benchmark, backend suy luận, tinynet, hoặc khi được yêu cầu làm một giai đoạn hay tác vụ trong docs/PROMPTS.md.
---

# Quy trình một tác vụ

1. **Định vị.** Luôn đọc `docs/STATE.md` và `docs/DECISIONS.md`. Không đọc toàn bộ `docs/PROGRESS.md` và `docs/PLAN.md`: chỉ đọc mục của tác vụ hiện tại trong `docs/PLAN.md` và vài mục cuối của `docs/PROGRESS.md` (hoặc tìm theo mã `SKG-n`).
2. **Lập kế hoạch.** Liệt kê file sẽ tạo/sửa, giao diện (chữ ký hàm, shape, kiểu, đơn vị) và cách kiểm chứng.
   Dừng lại chờ người dùng duyệt trước khi viết code.
3. **Tham chiếu Python** trong `python/skelguard/reference/<module>.py`, chỉ dùng numpy/scipy, rõ ràng hơn là nhanh.
4. **C++**: header `cpp/include/skelguard/<module>.hpp`, mã `cpp/src/<module>/`.
   Thêm file `.cpp` vào `skelguard_core` trong `CMakeLists.txt`.
5. **Binding** trong `cpp/bindings/module.cpp`, kiểm tra shape và ném lỗi có thông báo.
6. **Test**: `cpp/tests/test_<module>.cpp` cho ca biên; `tests/python/test_<module>.py` so C++ với tham chiếu
   trên dữ liệu ngẫu nhiên có seed cố định.
7. **Chạy** toàn bộ lệnh trong `AGENTS.md`. Chưa chạy thì không được nói là đã đạt.
8. **Ghi lại** vào `docs/STATE.md`, `docs/PROGRESS.md` (thêm 1 mục tối đa 5 dòng, không ghi đè mục cũ), và `docs/DECISIONS.md` (nếu có quyết định mới).

# Quy ước dữ liệu
- Box: `float32 [N,4]`, dạng `x1,y1,x2,y2`, pixel của ảnh gốc.
- Keypoint: `float32 [N,K,3]` = `x,y,conf`. Thứ tự khớp mặc định COCO-17.
- Thời gian: giây, `double`, tăng đơn điệu; không suy ra từ số khung.
- Ảnh: `uint8` HWC, BGR.
- Đầu vào rỗng (N = 0) là hợp lệ.

# Ngưỡng đạt
| Hạng mục | Ngưỡng |
| --- | --- |
| Hình học, đặc trưng so với tham chiếu | sai khác < 1e-5 |
| tinynet FP32 so với PyTorch | < 1e-4 |
| Tracker trên MOT17 | IDF1 không kém bản Python quá 1 điểm |
| INT8 | độ chính xác mất không quá 1 điểm |

# Phải dừng và hỏi
- Cần thêm phụ thuộc, đổi giao diện công khai, hoặc đổi quy ước dữ liệu.
- Kết quả không đạt ngưỡng sau 2 lần sửa.
- Đụng tới dữ liệu người thật (quay, tải, chia sẻ) hoặc giấy phép.
