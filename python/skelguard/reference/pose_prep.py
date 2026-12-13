"""Reference preprocessing and postprocessing for top-down RTMPose + YOLOX."""

from __future__ import annotations

import cv2
import numpy as np

from skelguard.reference.geometry import iou_matrix

IMAGENET_MEAN_RGB = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD_RGB = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_value: int = 114,
    center: bool = False,
) -> tuple[np.ndarray, float, float, float]:
    """Resize BGR uint8 image with aspect ratio preserved and pad to target (W, H).

    Returns (padded_image, scale, pad_x, pad_y) where:
        x_orig = (x_net - pad_x) / scale
        y_orig = (y_net - pad_y) / scale
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HWC BGR image, got shape {image.shape}")

    src_h, src_w = image.shape[:2]
    dst_w, dst_h = target_size
    if src_h <= 0 or src_w <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("Image and target dimensions must be positive")

    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((dst_h, dst_w, 3), pad_value, dtype=np.uint8)

    pad_x = float((dst_w - new_w) // 2) if center else 0.0
    pad_y = float((dst_h - new_h) // 2) if center else 0.0
    x0 = int(pad_x)
    y0 = int(pad_y)
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas, float(scale), pad_x, pad_y


def preprocess_yolox(
    image_bgr: np.ndarray,
    input_size: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, float, float, float]:
    """Prepare NCHW float32 tensor [1, 3, H, W] for official Megvii YOLOX ONNX."""
    padded, scale, pad_x, pad_y = letterbox(
        image_bgr, target_size=input_size, pad_value=114, center=False
    )
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    return tensor, scale, pad_x, pad_y


def nms_boxes(
    boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45
) -> np.ndarray:
    """Greedy NMS using reference IoU matrix; returns kept indices."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    order = np.argsort(-scores, kind="mergesort")
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = iou_matrix(boxes[i : i + 1], boxes[rest])[0]
        order = rest[ious <= iou_thr]
    return np.array(keep, dtype=np.int64)


def decode_yolox_raw(
    raw_output: np.ndarray,
    input_size: tuple[int, int] = (640, 640),
    strides: tuple[int, ...] = (8, 16, 32),
) -> np.ndarray:
    """Decode raw YOLOX grid output [N, 5+C] into pixel [cx, cy, w, h, obj, cls...] coordinates."""
    preds = np.array(raw_output, dtype=np.float32, copy=True)
    if preds.ndim == 3:
        preds = preds[0]
    if preds.shape[0] == 0:
        return preds

    dst_w, dst_h = input_size
    grids: list[np.ndarray] = []
    expanded_strides: list[np.ndarray] = []
    for stride in strides:
        hsize = dst_h // stride
        wsize = dst_w // stride
        yv, xv = np.meshgrid(np.arange(hsize), np.arange(wsize), indexing="ij")
        grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((*grid.shape[:2], 1), stride, dtype=np.float32))

    grid_cat = np.concatenate(grids, axis=1)[0].astype(np.float32)
    stride_cat = np.concatenate(expanded_strides, axis=1)[0].astype(np.float32)
    if grid_cat.shape[0] != preds.shape[0]:
        raise ValueError(
            f"YOLOX grid size {grid_cat.shape[0]} does not match predictions {preds.shape[0]}"
        )

    preds[:, :2] = (preds[:, :2] + grid_cat) * stride_cat
    preds[:, 2:4] = np.exp(preds[:, 2:4]) * stride_cat
    return preds


def decode_yolox_detections(
    predictions: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_shape: tuple[int, int],
    conf_thr: float = 0.5,
    nms_thr: float = 0.45,
    person_class_id: int = 0,
    decode_grid: bool = True,
    input_size: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, np.ndarray]:
    """Decode YOLOX predictions to person boxes float32 [N, 4] and scores float32 [N]."""
    preds = decode_yolox_raw(predictions, input_size=input_size) if decode_grid else predictions
    if preds.ndim == 3:
        preds = preds[0]
    if preds.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    obj_conf = preds[:, 4]
    cls_scores = preds[:, 5:]
    cls_ids = np.argmax(cls_scores, axis=1)
    cls_conf = cls_scores[np.arange(preds.shape[0]), cls_ids]
    scores = obj_conf * cls_conf

    mask = (cls_ids == person_class_id) & (scores >= conf_thr)
    if not np.any(mask):
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    sel = preds[mask]
    sel_scores = scores[mask].astype(np.float32)

    cx, cy, bw, bh = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
    x1 = (cx - bw * 0.5 - pad_x) / scale
    y1 = (cy - bh * 0.5 - pad_y) / scale
    x2 = (cx + bw * 0.5 - pad_x) / scale
    y2 = (cy + bh * 0.5 - pad_y) / scale

    orig_h, orig_w = orig_shape
    x1 = np.clip(x1, 0.0, float(orig_w))
    y1 = np.clip(y1, 0.0, float(orig_h))
    x2 = np.clip(x2, 0.0, float(orig_w))
    y2 = np.clip(y2, 0.0, float(orig_h))

    boxes = np.stack((x1, y1, x2, y2), axis=1).astype(np.float32)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid]
    sel_scores = sel_scores[valid]
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    keep = nms_boxes(boxes, sel_scores, iou_thr=nms_thr)
    return boxes[keep], sel_scores[keep]


def bbox_to_center_scale(
    box: np.ndarray,
    aspect_ratio: float = 192.0 / 256.0,
    padding: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert xyxy box [4] to MMPose (center[2], scale[2]) in original pixel units."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)

    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio

    scale = np.array([w * padding, h * padding], dtype=np.float32)
    return center, scale


def get_affine_transform(
    center: np.ndarray,
    scale: np.ndarray,
    output_size: tuple[int, int] = (192, 256),
    inv: bool = False,
) -> np.ndarray:
    """Compute 2x3 affine matrix mapping between original image and pose crop (W, H)."""
    src_w, src_h = float(scale[0]), float(scale[1])
    dst_w, dst_h = float(output_size[0]), float(output_size[1])

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)

    src[0] = center
    src[1] = center + np.array([0.0, -0.5 * src_w], dtype=np.float32)
    src[2] = _third_point(src[0], src[1])

    dst[0] = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32)
    dst[1] = np.array([dst_w * 0.5, dst_h * 0.5 - dst_w * 0.5], dtype=np.float32)
    dst[2] = _third_point(dst[0], dst[1])

    if inv:
        return cv2.getAffineTransform(dst, src).astype(np.float32)
    return cv2.getAffineTransform(src, dst).astype(np.float32)


def _third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)


def affine_warp_pose_input(
    image_bgr: np.ndarray,
    box: np.ndarray,
    input_size: tuple[int, int] = (192, 256),
    padding: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp person crop and normalize to RGB NCHW float32 [1, 3, H, W] for RTMPose."""
    dst_w, dst_h = input_size
    center, scale = bbox_to_center_scale(
        box, aspect_ratio=float(dst_w) / float(dst_h), padding=padding
    )
    warp_mat = get_affine_transform(center, scale, output_size=input_size, inv=False)
    warped_bgr = cv2.warpAffine(
        image_bgr, warp_mat, (dst_w, dst_h), flags=cv2.INTER_LINEAR
    )
    warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    normalized = (warped_rgb - IMAGENET_MEAN_RGB) / IMAGENET_STD_RGB
    tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    return tensor, center, scale


def decode_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    input_size: tuple[int, int] = (192, 256),
    simcc_split_ratio: float = 2.0,
) -> np.ndarray:
    """Decode SimCC outputs [1, K, W*r] and [1, K, H*r] to COCO-17 [K, 3] (x, y, conf)."""
    sx = np.asarray(simcc_x, dtype=np.float32)
    sy = np.asarray(simcc_y, dtype=np.float32)
    if sx.ndim == 3:
        sx = sx[0]
    if sy.ndim == 3:
        sy = sy[0]
    if sx.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)

    x_locs = np.argmax(sx, axis=-1).astype(np.float32)
    y_locs = np.argmax(sy, axis=-1).astype(np.float32)
    max_val_x = np.max(sx, axis=-1)
    max_val_y = np.max(sy, axis=-1)

    scores = 0.5 * (max_val_x + max_val_y)
    invalid = (max_val_x <= 0.0) | (max_val_y <= 0.0)

    kpts_crop = np.stack((x_locs, y_locs), axis=-1) / float(simcc_split_ratio)
    kpts_crop[invalid] = -1.0
    scores = np.where(invalid, 0.0, scores).astype(np.float32)

    inv_mat = get_affine_transform(center, scale, output_size=input_size, inv=True)
    ones = np.ones((kpts_crop.shape[0], 1), dtype=np.float32)
    kpts_h = np.concatenate((kpts_crop, ones), axis=1)
    kpts_orig = (inv_mat @ kpts_h.T).T.astype(np.float32)
    kpts_orig[invalid] = 0.0

    return np.concatenate((kpts_orig, scores[:, None]), axis=1).astype(np.float32)
