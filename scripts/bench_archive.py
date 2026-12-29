"""Compare the two upload scan modes without network, OCR, CLIP or secondary tagging."""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import Camera, load_settings, ROOT
from app.db import Database
from app.detector import Detector
from app.pipeline import CameraWorker


def compare(det, source, seconds):
    for adaptive in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            settings = load_settings()
            settings.raw["storage"] = {"database": str(Path(tmp)/"bench.db"), "snapshots": tmp}
            db = Database(settings.db_path)
            cam = Camera("bench", "Bench", str(source.resolve()), loop=False)
            events = []
            start = time.perf_counter()
            def emit(kind, data):
                if kind == "event":
                    events.append(time.perf_counter() - start)
            try:
                worker = CameraWorker(cam, settings, db, det, emit, realtime=False, source_tag="upload",
                                      fps=8, adaptive=adaptive, max_seconds=seconds, start_time=1700000000)
                worker.run()
                elapsed = time.perf_counter() - start
                if worker.status != "finished" or not worker.processed:
                    raise RuntimeError(worker.error or "No frames processed")
                print(source.name, "adaptive" if adaptive else "standard",
                      f"{elapsed:.2f}s, {worker.processed} frames, {len(events)} events,",
                      f"first {events[0]:.2f}s" if events else "no sightings",
                      worker.scan.stats() if adaptive else "", flush=True)
            finally:
                db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--weights", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--video", type=Path, default=ROOT / "samples/courtyard.mp4")
    args = parser.parse_args()
    if args.seconds < 1 or not args.video.is_file():
        parser.error("Use a local video file and positive duration")
    s = load_settings()
    model = Detector(args.weights, classes=s.get("model", "classes"),
                     class_confidence=s.get("model", "class_confidence"))
    print("Active:", model.label, "Quiet:", model.quiet_detector().label)
    with tempfile.TemporaryDirectory() as folder:
        quiet = Path(folder) / "synthetic-empty.avi"
        out = cv2.VideoWriter(str(quiet), cv2.VideoWriter_fourcc(*"MJPG"), 8, (640, 360))
        for _ in range(args.seconds * 8):
            out.write(np.full((360, 640, 3), 100, dtype=np.uint8))
        out.release()
        compare(model, quiet, args.seconds)
    compare(model, args.video, args.seconds)
