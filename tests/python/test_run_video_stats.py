import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


def _load_run_video_module():
    path = Path(__file__).resolve().parents[2] / "python" / "demo" / "run_video.py"
    spec = importlib.util.spec_from_file_location("run_video", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["run_video"] = module
    spec.loader.exec_module(module)
    return module


def test_pose_run_stats_synthetic():
    run_video = _load_run_video_module()
    stats = run_video.PoseRunStats(kpt_thr=0.3)

    # Frame 0: no people (N=0)
    stats.update(np.empty((0, 17, 3), dtype=np.float32))

    # Frame 1: 1 person, 17 keypoints: 2 low-conf (0.1, 0.2), 15 high-conf (0.8)
    kpts1 = np.zeros((1, 17, 3), dtype=np.float32)
    kpts1[0, :2, 2] = [0.1, 0.2]
    kpts1[0, 2:, 2] = 0.8
    stats.update(kpts1)

    # Frame 2: 2 people, all 34 keypoints at conf 0.5
    kpts2 = np.zeros((2, 17, 3), dtype=np.float32)
    kpts2[:, :, 2] = 0.5
    stats.update(kpts2)

    s = stats.summary()
    assert s["frames_with_person"] == 2
    assert s["frames_without_person"] == 1
    assert np.isclose(s["avg_people_per_frame"], 1.0)
    # Total keypoints = 17 + 34 = 51; sum = 0.1 + 0.2 + 15*0.8 + 34*0.5 = 29.3
    assert s["kpt_total_count"] == 51
    assert s["kpt_low_conf_count"] == 2
    assert np.isclose(s["mean_conf"], 29.3 / 51.0, atol=1e-5)
    assert np.isclose(s["low_conf_ratio"], 2.0 / 51.0, atol=1e-5)


def test_detector_stride_schedule():
    run_video = _load_run_video_module()
    assert run_video.should_run_detector(0, 3)
    assert not run_video.should_run_detector(1, 3)
    assert not run_video.should_run_detector(2, 3)
    assert run_video.should_run_detector(3, 3)


def test_detector_stride_rejects_zero():
    run_video = _load_run_video_module()
    with pytest.raises(ValueError):
        run_video.should_run_detector(0, 0)


def test_parse_args_defaults_to_4_threads(monkeypatch):
    run_video = _load_run_video_module()
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_video.py", "--video", "data/sample_01.mp4"],
    )
    args = run_video.parse_args()
    assert args.threads == 4
