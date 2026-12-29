from types import SimpleNamespace
import threading
import numpy as np

from app.archive_scan import ArchiveScan
from app.detector import Detector, MODEL_DIR
from app import detector


def batch(start, count=4):
    return [(np.zeros((90, 160, 3), dtype=np.uint8), i / 8, i / 8) for i in range(start, start + count)]


def test_quiet_probe_and_stationary_detection():
    scan = ArchiveScan()
    times = []
    for i in range(0, 80, 4):
        frames, quiet = scan.select(batch(i))
        times.extend(f[2] for f in frames)
        if frames:
            scan.record(frames, [[] for _ in frames], quiet)
    assert 20 < len(times) < 32 and max(np.diff(times)) <= 1
    assert scan.stats()["checked"] == len(times)
    scan.record(batch(80, 1), [[1]], True)
    assert scan.select(batch(81))[1] is False


def test_motion_restores_whole_batch_and_tail():
    scan = ArchiveScan()
    scan.select(batch(0))
    frames = batch(40)
    frames[-1][0][10:20, 10:20] = 255
    chosen, quiet = scan.select(frames)
    assert not quiet and chosen is frames
    assert len(scan.select(batch(44, 2))[0]) == 2


def test_model_cache_and_custom_weights(monkeypatch):
    calls = []
    main = SimpleNamespace(weights=MODEL_DIR / "yolo26s.pt", _lock=threading.Lock(),
                           _scout=None, confidence=.35, device="cpu", _classes=None,
                           class_confidence={}, names={0: "person"})
    scout = SimpleNamespace(names=main.names)
    def load(name, **kw):
        calls.append(name)
        return scout
    monkeypatch.setattr(detector, "Detector", load)
    assert Detector.quiet_detector(main) is scout
    assert Detector.quiet_detector(main) is scout
    assert calls == ["small"]
    main.weights = MODEL_DIR / "custom.pt"
    assert Detector.quiet_detector(main) is main
