"""Demo: detect people (YOLOX Apache-2.0) and estimate COCO-17 pose (RTMPose) on CPU."""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from skelguard.reference.pose_prep import (
    affine_warp_pose_input,
    decode_simcc,
    decode_yolox_detections,
    preprocess_yolox,
)

COCO17_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def create_session(model_path: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def get_total_ram_gb() -> float | None:
    """Return total physical RAM in GiB, or None if unavailable."""
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullTotalPhys / (1024**3)
        return None
    if hasattr(os, "sysconf"):
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024**3)
    return None


@dataclass
class PoseRunStats:
    """Accumulates per-frame person/keypoint quantitative metrics."""

    kpt_thr: float = 0.3
    frames_with_person: int = 0
    frames_without_person: int = 0
    total_people: int = 0
    kpt_conf_sum: float = 0.0
    kpt_total_count: int = 0
    kpt_low_conf_count: int = 0

    def update(self, keypoints: np.ndarray) -> None:
        num_people = int(keypoints.shape[0])
        if num_people > 0:
            self.frames_with_person += 1
            self.total_people += num_people
            confs = keypoints[:, :, 2]
            self.kpt_conf_sum += float(np.sum(confs))
            self.kpt_total_count += int(confs.size)
            self.kpt_low_conf_count += int(np.sum(confs < self.kpt_thr))
        else:
            self.frames_without_person += 1

    def summary(self) -> dict[str, float | int]:
        total_frames = self.frames_with_person + self.frames_without_person
        avg_people = (self.total_people / total_frames) if total_frames > 0 else 0.0
        mean_conf = (
            self.kpt_conf_sum / self.kpt_total_count
            if self.kpt_total_count > 0
            else 0.0
        )
        low_conf_ratio = (
            self.kpt_low_conf_count / self.kpt_total_count
            if self.kpt_total_count > 0
            else 0.0
        )
        return {
            "frames_with_person": self.frames_with_person,
            "frames_without_person": self.frames_without_person,
            "avg_people_per_frame": avg_people,
            "mean_conf": mean_conf,
            "low_conf_ratio": low_conf_ratio,
            "kpt_low_conf_count": self.kpt_low_conf_count,
            "kpt_total_count": self.kpt_total_count,
        }


def draw_poses(
    frame: np.ndarray,
    boxes: np.ndarray,
    keypoints: np.ndarray,
    kpt_thr: float = 0.3,
) -> np.ndarray:
    out = frame.copy()
    for i in range(boxes.shape[0]):
        x1, y1, x2, y2 = boxes[i].astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        kpts = keypoints[i]
        for a, b in COCO17_EDGES:
            if kpts[a, 2] >= kpt_thr and kpts[b, 2] >= kpt_thr:
                pt1 = (int(round(kpts[a, 0])), int(round(kpts[a, 1])))
                pt2 = (int(round(kpts[b, 0])), int(round(kpts[b, 1])))
                cv2.line(out, pt1, pt2, (0, 255, 0), 2)
        for j in range(kpts.shape[0]):
            if kpts[j, 2] >= kpt_thr:
                pt = (int(round(kpts[j, 0])), int(round(kpts[j, 1])))
                cv2.circle(out, pt, 3, (0, 0, 255), -1)
    return out


def summarize_ms(samples_ms: list[float]) -> tuple[float, float]:
    if not samples_ms:
        return 0.0, 0.0
    arr = np.asarray(samples_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def should_run_detector(frame_idx: int, detector_stride: int) -> bool:
    if detector_stride < 1:
        raise ValueError("detector_stride must be at least 1")
    return frame_idx % detector_stride == 0


def run_video(args: argparse.Namespace) -> None:
    video_path = Path(args.video)
    out_path = Path(args.out)
    det_path = Path(args.det_model)
    pose_path = Path(args.pose_model)

    for p in (video_path, det_path, pose_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = (
        None
        if args.no_write
        else cv2.VideoWriter(str(out_path), fourcc, src_fps, (width, height))
    )
    if writer is not None and not writer.isOpened():
        raise RuntimeError(f"Cannot open output video writer: {out_path}")

    threads = args.threads if args.threads > 0 else (os.cpu_count() or 1)
    cv2.setNumThreads(threads)
    det_sess = create_session(det_path, threads)
    pose_sess = create_session(pose_path, threads)
    det_in_name = det_sess.get_inputs()[0].name
    pose_in_name = pose_sess.get_inputs()[0].name

    step_names = (
        "read",
        "det_pre",
        "det_onnx",
        "det_post",
        "pose_pre",
        "pose_onnx",
        "simcc_decode",
        "draw",
        "write",
    )
    step_times_ms: dict[str, list[float]] = {k: [] for k in step_names}
    det_times_ms: list[float] = []
    pose_times_ms: list[float] = []
    total_times_ms: list[float] = []
    stats = PoseRunStats(kpt_thr=args.kpt_thr)
    frame_idx = 0
    t_run_start = time.perf_counter()
    boxes = np.empty((0, 4), dtype=np.float32)
    reuse_count = 0

    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            t_r0 = time.perf_counter()
            ok, frame = cap.read()
            t_r1 = time.perf_counter()
            if not ok:
                break

            t0 = time.perf_counter()
            t_dp = t0
            t_do = t0
            t1 = t0
            if should_run_detector(frame_idx, args.detector_stride):
                det_tensor, scale, pad_x, pad_y = preprocess_yolox(frame, (640, 640))
                t_dp = time.perf_counter()
                det_out = det_sess.run(None, {det_in_name: det_tensor})[0]
                t_do = time.perf_counter()
                boxes, _ = decode_yolox_detections(
                    det_out,
                    scale=scale,
                    pad_x=pad_x,
                    pad_y=pad_y,
                    orig_shape=(height, width),
                    conf_thr=args.conf_thr,
                    nms_thr=args.nms_thr,
                    decode_grid=True,
                    input_size=(640, 640),
                )
                t1 = time.perf_counter()
            else:
                reuse_count += 1

            poses: list[np.ndarray] = []
            pose_pre_s = 0.0
            pose_onnx_s = 0.0
            simcc_s = 0.0
            for box in boxes:
                tp0 = time.perf_counter()
                pose_tensor, center, pscale = affine_warp_pose_input(
                    frame, box, input_size=(192, 256)
                )
                tp1 = time.perf_counter()
                simcc_x, simcc_y = pose_sess.run(None, {pose_in_name: pose_tensor})
                tp2 = time.perf_counter()
                kpts = decode_simcc(
                    simcc_x, simcc_y, center, pscale, input_size=(192, 256)
                )
                tp3 = time.perf_counter()
                pose_pre_s += tp1 - tp0
                pose_onnx_s += tp2 - tp1
                simcc_s += tp3 - tp2
                poses.append(kpts)
            t2 = time.perf_counter()

            keypoints = (
                np.stack(poses, axis=0)
                if poses
                else np.empty((0, 17, 3), dtype=np.float32)
            )
            td0 = time.perf_counter()
            vis = draw_poses(frame, boxes, keypoints, kpt_thr=args.kpt_thr)
            td1 = time.perf_counter()
            if writer is not None:
                writer.write(vis)
            td2 = time.perf_counter()
            stats.update(keypoints)

            if frame_idx >= args.warmup:
                step_times_ms["read"].append((t_r1 - t_r0) * 1000.0)
                step_times_ms["det_pre"].append((t_dp - t0) * 1000.0)
                step_times_ms["det_onnx"].append((t_do - t_dp) * 1000.0)
                step_times_ms["det_post"].append((t1 - t_do) * 1000.0)
                step_times_ms["pose_pre"].append(pose_pre_s * 1000.0)
                step_times_ms["pose_onnx"].append(pose_onnx_s * 1000.0)
                step_times_ms["simcc_decode"].append(simcc_s * 1000.0)
                step_times_ms["draw"].append((td1 - td0) * 1000.0)
                step_times_ms["write"].append((td2 - td1) * 1000.0)
                det_times_ms.append((t1 - t0) * 1000.0)
                pose_times_ms.append((t2 - t1) * 1000.0)
                total_times_ms.append((td2 - t_r0) * 1000.0)
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(
                    f"Progress: {frame_idx} frames | {time.perf_counter() - t_run_start:.2f}s",
                    flush=True,
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    det_p50, det_p95 = summarize_ms(det_times_ms)
    pose_p50, pose_p95 = summarize_ms(pose_times_ms)
    tot_p50, tot_p95 = summarize_ms(total_times_ms)
    fps_p50 = (1000.0 / tot_p50) if tot_p50 > 0 else 0.0
    fps_avg = (
        1000.0 / (sum(total_times_ms) / len(total_times_ms))
        if total_times_ms
        else 0.0
    )

    import onnxruntime as ort

    ram_gb = get_total_ram_gb()
    ram_str = f"{ram_gb:.1f} GiB" if ram_gb is not None else "unknown"
    s = stats.summary()
    route = "reference" if args.detector_stride == 1 else f"fast(detector_stride={args.detector_stride})"
    output = "disabled" if args.no_write else str(out_path)
    print(f"Video: {video_path} -> {output}")
    print(f"Route: {route} | Detector reuse frames: {reuse_count}")
    print(f"Resolution: {width}x{height} | Frames: {frame_idx} (warmup skipped: {min(args.warmup, frame_idx)})")
    print(f"Threads (intra_op): {threads} | Machine: {platform.system()} {platform.machine()} ({platform.processor()}) | RAM: {ram_str}")
    print(f"ONNX Runtime: {ort.__version__} (CPUExecutionProvider)")
    print(f"Detector (YOLOX-s): p50={det_p50:.2f} ms, p95={det_p95:.2f} ms")
    print(f"Pose (RTMPose-s):   p50={pose_p50:.2f} ms, p95={pose_p95:.2f} ms")
    print(f"Total pipeline:     p50={tot_p50:.2f} ms, p95={tot_p95:.2f} ms | FPS(p50)={fps_p50:.2f}, FPS(avg)={fps_avg:.2f}")
    print(
        f"Detections: frames_with_person={s['frames_with_person']}, "
        f"frames_without_person={s['frames_without_person']}, "
        f"avg_people_per_frame={s['avg_people_per_frame']:.2f}"
    )
    print(
        f"Keypoints: mean_conf={s['mean_conf']:.4f}, "
        f"conf<{args.kpt_thr:.1f}_ratio={s['low_conf_ratio']:.4f} ({s['kpt_low_conf_count']}/{s['kpt_total_count']})"
    )
    print("Step timings (ms/frame):")
    for name in step_names:
        sp50, sp95 = summarize_ms(step_times_ms[name])
        print(f"  {name:12s}: p50={sp50:7.2f}, p95={sp95:7.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SkelGuard CPU Pose Demo (YOLOX + RTMPose)")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--out", default="data/out_pose.mp4", help="Path to output video")
    parser.add_argument("--det-model", default="models/yolox_s.onnx", help="YOLOX ONNX path")
    parser.add_argument("--pose-model", default="models/rtmpose_s_body7_256x192.onnx", help="RTMPose ONNX path")
    parser.add_argument("--conf-thr", type=float, default=0.5, help="Detector confidence threshold")
    parser.add_argument("--nms-thr", type=float, default=0.45, help="Detector NMS IoU threshold")
    parser.add_argument("--kpt-thr", type=float, default=0.3, help="Keypoint draw threshold")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup frames to skip in FPS stats")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra_op threads")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0=all)")
    parser.add_argument("--detector-stride", type=int, default=1, help="Run detector every N frames and reuse boxes")
    parser.add_argument("--no-write", action="store_true", help="Skip output video encoding")
    return parser.parse_args()


if __name__ == "__main__":
    run_video(parse_args())
