"""Demo: detect people (YOLOX Apache-2.0) and estimate COCO-17 pose (RTMPose) on CPU."""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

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


def create_session(model_path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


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
    writer = cv2.VideoWriter(str(out_path), fourcc, src_fps, (width, height))

    threads = args.threads if args.threads > 0 else (os.cpu_count() or 1)
    det_sess = create_session(det_path, threads)
    pose_sess = create_session(pose_path, threads)
    det_in_name = det_sess.get_inputs()[0].name
    pose_in_name = pose_sess.get_inputs()[0].name

    det_times_ms: list[float] = []
    pose_times_ms: list[float] = []
    total_times_ms: list[float] = []
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            det_tensor, scale, pad_x, pad_y = preprocess_yolox(frame, (640, 640))
            det_out = det_sess.run(None, {det_in_name: det_tensor})[0]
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

            poses: list[np.ndarray] = []
            for box in boxes:
                pose_tensor, center, pscale = affine_warp_pose_input(
                    frame, box, input_size=(192, 256)
                )
                simcc_x, simcc_y = pose_sess.run(None, {pose_in_name: pose_tensor})
                kpts = decode_simcc(
                    simcc_x, simcc_y, center, pscale, input_size=(192, 256)
                )
                poses.append(kpts)
            t2 = time.perf_counter()

            keypoints = (
                np.stack(poses, axis=0)
                if poses
                else np.empty((0, 17, 3), dtype=np.float32)
            )
            vis = draw_poses(frame, boxes, keypoints, kpt_thr=args.kpt_thr)
            writer.write(vis)

            if frame_idx >= args.warmup:
                det_times_ms.append((t1 - t0) * 1000.0)
                pose_times_ms.append((t2 - t1) * 1000.0)
                total_times_ms.append((t2 - t0) * 1000.0)
            frame_idx += 1
    finally:
        cap.release()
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

    print(f"Video: {video_path} -> {out_path}")
    print(f"Resolution: {width}x{height} | Frames: {frame_idx} (warmup skipped: {min(args.warmup, frame_idx)})")
    print(f"Threads (intra_op): {threads} | Machine: {platform.system()} {platform.machine()} ({platform.processor()})")
    print(f"ONNX Runtime: {ort.__version__} (CPUExecutionProvider)")
    print(f"Detector (YOLOX-s): p50={det_p50:.2f} ms, p95={det_p95:.2f} ms")
    print(f"Pose (RTMPose-s):   p50={pose_p50:.2f} ms, p95={pose_p95:.2f} ms")
    print(f"Total pipeline:     p50={tot_p50:.2f} ms, p95={tot_p95:.2f} ms | FPS(p50)={fps_p50:.2f}, FPS(avg)={fps_avg:.2f}")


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
    parser.add_argument("--threads", type=int, default=0, help="ONNX Runtime intra_op threads (0=auto)")
    return parser.parse_args()


if __name__ == "__main__":
    run_video(parse_args())
