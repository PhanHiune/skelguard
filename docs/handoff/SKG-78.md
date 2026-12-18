# Handoff SKG-78

- Mục tiêu: bảng p50/p95 từng bước, nguyên nhân chậm, đường nhanh khớp đường tham chiếu, FPS theo đường, luồng tốt nhất.
- Đạt: quét 20 khung: 4 thread 1003 ms/khung, 1 thread 1405 ms, 8 thread 2033 ms, 12 thread 3211 ms.
- Đạt: 100 khung, no-write, 4 thread: tham chiếu 991 ms p50 (1.01 FPS); fast stride=3 112 ms p50 (8.90 FPS).
- Đạt: fast và tham chiếu cùng 63 frame có người/37 không có người trên 100 khung; mean_conf 0.5953 vs 0.5948.
- Chưa đạt: so sánh keypoint từng khung ở mức 1e-5 chưa có.
- File: `python/demo/run_video.py`; `tests/python/test_run_video_stats.py`.
- Sửa: thêm `--detector-stride`, `--no-write`, mặc định 4 thread, ghi route/timing.
- Test: pytest 14/14; CMake/ctest 1/1.
- Vấn đề mở: xác nhận song song keypoint từng khung fast vs reference trước khi coi khớp.
- Bước kế: chạy 1127 khung route tham chiếu/nhanh và 3 lần SKG-14 sau Review.
