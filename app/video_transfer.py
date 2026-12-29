"""Receive an upload once, then publish it by renaming on the same filesystem."""
from pathlib import Path
from tempfile import NamedTemporaryFile

from anyio import to_thread
from fastapi import HTTPException

TOO_BIG = "That video is too big. The limit is set in config.yaml (uploads, max_mb)."
INVALID = "This file could not be opened as a video. Try an mp4 file."


def _video_header(head):
    return (head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot")
            or (head[:4] == b"RIFF" and head[8:11] == b"AVI")
            or head.startswith(b"\x1a\x45\xdf\xa3"))


async def receive(directory: Path, suffix: str, chunks, limit: int, expected: int | None, check_space=None):
    """Return a closed staging file. The caller owns it only after success."""
    if expected is not None and expected > limit:
        raise HTTPException(413, TOO_BIG)
    directory.mkdir(parents=True, exist_ok=True)
    size = 0
    pending = bytearray()
    checked = False
    with NamedTemporaryFile(dir=directory, prefix=".incoming-", suffix=suffix, delete=False) as dest:
        path = Path(dest.name)
        try:
            async for chunk in chunks:
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, TOO_BIG)
                pending.extend(chunk)
                if not checked and size >= 16:
                    if not _video_header(bytes(pending[:16])):
                        raise HTTPException(400, INVALID)
                    checked = True
                if len(pending) >= 1024 * 1024:
                    if check_space:
                        check_space(len(pending))
                    await to_thread.run_sync(dest.write, pending)
                    pending.clear()
            if not checked or (expected is not None and size != expected):
                raise HTTPException(400, INVALID)
            if pending:
                if check_space:
                    check_space(len(pending))
                await to_thread.run_sync(dest.write, pending)
            await to_thread.run_sync(dest.close)
            return path
        except BaseException:
            try:
                dest.close()
            finally:
                path.unlink(missing_ok=True)
            raise


def duration(path: Path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not cap.read()[0]:
            raise HTTPException(400, INVALID)
        return (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 25)
    finally:
        cap.release()
