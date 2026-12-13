# Tiến độ

Giai đoạn hiện tại: 1

## Quyết định còn treo (chỉ người dùng chốt)
- [ ] 2–3 hành vi cần phát hiện, và thế nào là một cảnh báo đúng
- [ ] Mã nguồn mở hay đóng -> mô hình pose (Ultralytics là AGPL-3.0 hoặc trả phí)
- [ ] Dữ liệu: ARAL đã tải được chưa, nếu chưa dùng NTU RGB+D 120
- [ ] Số giờ thực tế mỗi tuần

## Nhật ký
- Sườn ban đầu: IoU (tham chiếu + C++ + binding + test), giao diện backend, CI.
- Chốt kế hoạch: theo `docs/PLAN.md` và `AGENTS.md`, giữ thêm từ `README.md` gốc 2 nguyên tắc bắt buộc (không nhận diện khuôn mặt; cảnh báo phải có người duyệt).
- Môi trường Windows đã đạt (không dùng WSL; dùng Visual Studio 2022 Build Tools MSVC 19.44.35230.0, Python 3.10.11 tại `skelguard/.venv`, CMake 4.4.2, Git 2.46.2):
  - `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` → thành công (`numpy-2.2.6`, `pytest-9.2.0`, `skelguard-0.1.0`).
  - `.\.venv\Scripts\python.exe -m pytest -v` → `5 passed in 2.10s`.
  - `cmake -S . -B build/cpp -DSKELGUARD_TESTS=ON -DSKELGUARD_PYTHON=OFF` → thành công (tải GoogleTest `v1.15.2`).
  - `cmake --build build/cpp --config Release` → thành công (`skelguard_core.lib`, `skelguard_tests.exe`).
  - `ctest --test-dir build/cpp -C Release --output-on-failure` → `1/1` (`100% tests passed`, `Iou.IdenticalPartialAndDegenerate`).
- Tác vụ 1.1 (CI Windows, Linux x86, Linux ARM) đạt: tách repo riêng tại `https://github.com/PhanHiune/skelguard` (private), GitHub Actions run `49011714658` xanh cả 3 job (`windows-latest` 1m52s, `ubuntu-latest` 29s, `ubuntu-24.04-arm` 34s).
