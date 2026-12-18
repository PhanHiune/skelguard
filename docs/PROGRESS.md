# Tiến độ

Giai đoạn hiện tại: 1

## Quyết định còn treo (chỉ người dùng chốt)
- [x] 2–3 hành vi cần phát hiện, và thế nào là một cảnh báo đúng → Đã chốt: (a) xâm nhập vùng cấm, (b) lảng vảng (dwell time), (c) ngã.
- [x] Mã nguồn mở hay đóng -> mô hình pose (Ultralytics là AGPL-3.0 hoặc trả phí) → Đã chốt: RTMPose (Apache-2.0) + YOLOX-s (Apache-2.0, COCO). Không dùng Ultralytics. (Lưu ý: Trọng số pose body7 có hạn chế phi thương mại; cần thay bằng checkpoint COCO-only hoặc tự huấn luyện trước khi phát hành thương mại.)
- [ ] Dữ liệu: ARAL đã tải được chưa, nếu chưa dùng NTU RGB+D 120
- [ ] Số giờ thực tế mỗi tuần

## Nhật ký
- `2026-12-13 | SKG-2 | d9562a2 | .\.venv\Scripts\python.exe -m pytest -v; cmake/ctest | pytest 5/5 (2.10s), ctest 1/1 (0.13s) trên Windows MSVC 19.44, không dùng WSL.`
- `2026-12-13 | SKG-13 | c1f7ac0 | gh run watch 49011714658 | CI 3/3 job xanh: windows-latest 1m52s, ubuntu-latest 29s, ubuntu-24.04-arm 34s.`
- `2026-12-13 | SKG-14 (một phần) | 328dae6 | gh run view 49072512902 | pose_prep + golden tests + run_video + deps/LICENSES; pytest 10/10, ctest 1/1, CI 3/3 job xanh (win 1m23s, linux x86 45s, linux arm 24s). Chờ video mẫu.`
- `2026-12-18 | SKG-78 | chưa commit | pytest 14/14; ctest 1/1 | Demo: 4 thread là tốt nhất; 100 khung fast stride=3 đạt FPS(p50)=8.90 vs reference 1.01 (no-write).`
