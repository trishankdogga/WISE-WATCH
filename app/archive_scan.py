"""Opt-in sampling for uploaded files. Decisions use video time, never wall time."""
import cv2


class ArchiveScan:
    def __init__(self):
        self.previous = None
        self.active_until = 2.0
        self.last_checked = -1.0
        self.candidates = self.checked = self.quiet_checks = 0

    def select(self, batch):
        """Keep the entire batch containing a change, including frames before it."""
        self.candidates += len(batch)
        for frame, _, pos in batch:
            gray = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            if self.previous is not None:
                delta = cv2.absdiff(gray, self.previous)
                if cv2.countNonZero(cv2.threshold(delta, 18, 255, cv2.THRESH_BINARY)[1]) >= 12:
                    self.active_until = pos + 2.0
            self.previous = gray
        quiet = batch[0][2] > self.active_until
        if not quiet:
            self.last_checked = batch[-1][2]
            return batch, False
        selected = []
        for item in batch:
            if item[2] - self.last_checked >= 1.0 - 1e-6:
                selected.append(item)
                self.last_checked = item[2]
        return selected, True

    def record(self, selected, detections, quiet):
        self.checked += len(selected)
        if quiet:
            self.quiet_checks += len(selected)
        # Even a stationary person or bag warrants full-rate tracking.
        if any(len(boxes) for boxes in detections):
            self.active_until = max(self.active_until, selected[-1][2] + 4.0)

    def stats(self):
        return {"mode": "adaptive", "candidates": self.candidates, "checked": self.checked,
                "quiet_checks": self.quiet_checks}
