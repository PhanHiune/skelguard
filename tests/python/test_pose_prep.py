import numpy as np

from skelguard.reference.pose_prep import (
    affine_warp_pose_input,
    bbox_to_center_scale,
    decode_simcc,
    decode_yolox_detections,
    get_affine_transform,
    letterbox,
    preprocess_yolox,
)


def test_letterbox_preserves_aspect_and_inverse_maps():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    canvas, scale, pad_x, pad_y = letterbox(img, target_size=(640, 640), center=True)
    assert canvas.shape == (640, 640, 3)
    assert canvas.dtype == np.uint8
    assert np.isclose(scale, 1.0)
    assert pad_x == 0.0
    assert pad_y == 140.0

    tensor, s2, px2, py2 = preprocess_yolox(img, input_size=(640, 640))
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert np.isclose(s2, 1.0)
    assert px2 == 0.0 and py2 == 0.0


def test_decode_yolox_detections_empty_and_person_nms():
    empty_pred = np.zeros((1, 0, 85), dtype=np.float32)
    boxes, scores = decode_yolox_detections(
        empty_pred,
        scale=1.0,
        pad_x=0.0,
        pad_y=0.0,
        orig_shape=(480, 640),
        decode_grid=False,
    )
    assert boxes.shape == (0, 4)
    assert scores.shape == (0,)

    # Two overlapping person boxes (class 0) and one car box (class 2)
    preds = np.zeros((1, 3, 85), dtype=np.float32)
    preds[0, 0, :5] = [100.0, 150.0, 60.0, 120.0, 0.9]
    preds[0, 0, 5] = 0.9
    preds[0, 1, :5] = [102.0, 152.0, 60.0, 120.0, 0.8]
    preds[0, 1, 5] = 0.8
    preds[0, 2, :5] = [300.0, 300.0, 80.0, 80.0, 0.95]
    preds[0, 2, 7] = 0.95

    boxes, scores = decode_yolox_detections(
        preds,
        scale=0.5,
        pad_x=0.0,
        pad_y=0.0,
        orig_shape=(480, 640),
        conf_thr=0.5,
        nms_thr=0.45,
        decode_grid=False,
    )
    assert boxes.shape == (1, 4)
    assert boxes.dtype == np.float32
    assert np.allclose(boxes[0], [140.0, 180.0, 260.0, 420.0], atol=1e-4)
    assert np.isclose(scores[0], 0.81, atol=1e-5)


def test_affine_warp_and_simcc_roundtrip():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    box = np.array([100.0, 80.0, 220.0, 320.0], dtype=np.float32)

    tensor, center, scale = affine_warp_pose_input(img, box, input_size=(192, 256))
    assert tensor.shape == (1, 3, 256, 192)
    assert tensor.dtype == np.float32

    # Place joint 0 exactly at crop center (96, 128) -> simcc index (192, 256)
    simcc_x = np.zeros((1, 17, 192 * 2), dtype=np.float32)
    simcc_y = np.zeros((1, 17, 256 * 2), dtype=np.float32)
    simcc_x[0, 0, 192] = 0.9
    simcc_y[0, 0, 256] = 0.8

    kpts = decode_simcc(simcc_x, simcc_y, center, scale, input_size=(192, 256))
    assert kpts.shape == (17, 3)
    assert kpts.dtype == np.float32
    assert np.allclose(kpts[0, :2], center, atol=1e-3)
    assert np.isclose(kpts[0, 2], 0.85, atol=1e-5)
    assert np.allclose(kpts[1], [0.0, 0.0, 0.0], atol=1e-5)


def test_affine_forward_inverse_consistency():
    box = np.array([50.0, 40.0, 170.0, 280.0], dtype=np.float32)
    center, scale = bbox_to_center_scale(box, aspect_ratio=192.0 / 256.0)
    fwd = get_affine_transform(center, scale, (192, 256), inv=False)
    inv = get_affine_transform(center, scale, (192, 256), inv=True)
    pt = np.array([center[0], center[1], 1.0], dtype=np.float32)
    crop_pt = fwd @ pt
    back_pt = inv @ np.array([crop_pt[0], crop_pt[1], 1.0], dtype=np.float32)
    assert np.allclose(back_pt, center, atol=1e-3)


def test_golden_affine_and_simcc_hand_calculated():
    """Golden test with hand-calculated values for future C++ parity."""
    # Case 1: centered at (96, 128) with scale = 1.25 * (192, 256) = (240, 320)
    # Hand calculation:
    #   dst_w / src_w = 192 / 240 = 0.8, dst_h / src_h = 256 / 320 = 0.8
    #   x' = 0.8 * (x - 96) + 96 = 0.8*x + 19.2
    #   y' = 0.8 * (y - 128) + 128 = 0.8*y + 25.6
    center = np.array([96.0, 128.0], dtype=np.float32)
    scale = np.array([240.0, 320.0], dtype=np.float32)
    fwd = get_affine_transform(center, scale, (192, 256), inv=False)
    expected_fwd = np.array([[0.8, 0.0, 19.2], [0.0, 0.8, 25.6]], dtype=np.float32)
    assert np.allclose(fwd, expected_fwd, atol=1e-5)

    # Joint 0 at SimCC indices (240, 200), split_ratio=2 -> crop (120.0, 100.0)
    # Inverse map: x = (120.0 - 19.2) / 0.8 = 126.0; y = (100.0 - 25.6) / 0.8 = 93.0
    # Confidence: 0.5 * (0.7 + 0.9) = 0.8
    simcc_x = np.zeros((1, 17, 192 * 2), dtype=np.float32)
    simcc_y = np.zeros((1, 17, 256 * 2), dtype=np.float32)
    simcc_x[0, 0, 240] = 0.7
    simcc_y[0, 0, 200] = 0.9

    kpts = decode_simcc(simcc_x, simcc_y, center, scale, input_size=(192, 256))
    assert np.allclose(kpts[0], [126.0, 93.0, 0.8], atol=1e-5)
    assert np.allclose(kpts[1:], 0.0, atol=1e-5)

    # Case 2: non-centered (200, 300) with scale = 2.0 * (192, 256) = (384, 512)
    # Hand calculation:
    #   fwd scale = 192 / 384 = 0.5
    #   x' = 0.5 * (x - 200) + 96  = 0.5*x - 4.0
    #   y' = 0.5 * (y - 300) + 128 = 0.5*y - 22.0
    #   inv: x = 2.0 * (x' - 96) + 200 = 2.0*x' + 8.0
    #        y = 2.0 * (y' - 128) + 300 = 2.0*y' + 44.0
    center2 = np.array([200.0, 300.0], dtype=np.float32)
    scale2 = np.array([384.0, 512.0], dtype=np.float32)
    fwd2 = get_affine_transform(center2, scale2, (192, 256), inv=False)
    inv2 = get_affine_transform(center2, scale2, (192, 256), inv=True)
    assert np.allclose(fwd2, [[0.5, 0.0, -4.0], [0.0, 0.5, -22.0]], atol=1e-5)
    assert np.allclose(inv2, [[2.0, 0.0, 8.0], [0.0, 2.0, 44.0]], atol=1e-5)

    # Joint 3 at SimCC indices (100, 150) -> crop (50.0, 75.0)
    # Original: x = 2.0*50.0 + 8.0 = 108.0; y = 2.0*75.0 + 44.0 = 194.0
    # Confidence: 0.5 * (0.6 + 0.8) = 0.7
    simcc_x2 = np.zeros((1, 17, 192 * 2), dtype=np.float32)
    simcc_y2 = np.zeros((1, 17, 256 * 2), dtype=np.float32)
    simcc_x2[0, 3, 100] = 0.6
    simcc_y2[0, 3, 150] = 0.8

    kpts2 = decode_simcc(simcc_x2, simcc_y2, center2, scale2, input_size=(192, 256))
    assert np.allclose(kpts2[3], [108.0, 194.0, 0.7], atol=1e-5)
    assert np.allclose(kpts2[:3], 0.0, atol=1e-5)
    assert np.allclose(kpts2[4:], 0.0, atol=1e-5)
