# Trạng thái dự án SkelGuard

## Ánh xạ `PLAN.md` <-> Notion (`SKG-n`)
| GĐ / Tác vụ (`PLAN.md` & `PROMPTS.md`) | Notion `SKG-n` |
|---|---|
| GĐ 1: 1.1 CI 3 OS | `SKG-2` (repo), `SKG-13` (CI) |
| GĐ 1: 1.2 Demo pose CPU (`run_video.py`) | `SKG-14` |
| GĐ 1: 1.3 Demo IoU + vùng cấm | `SKG-33` (demo MVP) |
| GĐ 2: 2.1–2.4 Kalman, Hungarian, ByteTrack | `SKG-10`, `SKG-16`, `SKG-23` |
| GĐ 3: 3.1–3.3 `IInferenceBackend`, OpenVINO | `SKG-9`, `SKG-24` |
| GĐ 4: 4.1–4.3 Chuẩn hóa, đặc trưng (gồm ngã), EMA | `SKG-11`, `SKG-19` |
| GĐ 5: 5.1–5.3 Luật, hysteresis, pipeline C++ | `SKG-29`, `SKG-30`, `SKG-31` |
| GĐ 6: 6.0–6.4 `tinynet` PyTorch + C++ (mô hình ngã) | `SKG-17`, `SKG-25`, `SKG-26`, `SKG-28` |
| GĐ 7–9: INT8, ONNX RT/ARM, ARAL/FAR/điện | `SKG-39..40`, `SKG-45..46`, `SKG-51..54` |
| Chưa ánh xạ | `SKG-12`, `SKG-15`, `SKG-20`, `SKG-21`, `SKG-26`, `SKG-27` |

## Mục tiêu hiện tại
Tối ưu demo PERC (`SKG-78`): đo p50/p95 từng bước, tìm luồng tốt nhất và đường detector thưa khung.

## Đã xong
- `SKG-2` (một phần) | Môi trường Windows + tách repo git `skelguard/` | `d9562a2` | `pytest 5/5`, `ctest 1/1`
- `SKG-13` (1.1) | CI Windows, Linux x86, Linux ARM | `c1f7ac0` | CI run `49011714658` xanh 3/3 job
- `SKG-14` (một phần 1.2) | `pose_prep.py`, `test_pose_prep.py`, `run_video.py`, `requirements.txt`, `docs/LICENSES.md`, `.github/workflows/ci.yml` | `328dae6` | `pytest 10/10`, `ctest 1/1`, CI run `49072512902` xanh 3/3 job

## Đang làm / Tiếp theo
1. **SKG-78** đã tối ưu nhánh benchmark; test và build xanh.
2. **Tiếp theo:** hoàn tất đo 1127 khung sau tối ưu, rồi đóng `SKG-14`.

## Quyết định đã chốt
Xem chi tiết tại [docs/DECISIONS.md](DECISIONS.md).

## Rào cản / câu hỏi chờ tôi
- `SKG-14` chờ lặp 1127 khung bằng đường tham chiếu/nhanh sau khi SKG-78 Review.
- ARAL chưa rõ có tải được không (chốt giữa ARAL và NTU RGB+D 120).

## Lệnh build/test chuẩn
```powershell
.\.venv\Scripts\python.exe -m pytest -v
cmake -S . -B build/cpp -DSKELGUARD_TESTS=ON -DSKELGUARD_PYTHON=OFF
cmake --build build/cpp --config Release
ctest --test-dir build/cpp -C Release --output-on-failure
```

## Bẫy đã gặp
- CI thiếu `opencv-python-headless` gây lỗi import `cv2` ở `test_pose_prep.py`.
- Windows: luôn dùng `.\.venv\Scripts\python.exe -m ...`, không gọi `pip.exe`/`pytest.exe`; thư mục cha có `.venv` riêng nên phải chạy đúng trong `skelguard/`.
