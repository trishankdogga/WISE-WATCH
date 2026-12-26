import asyncio
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from app.video_transfer import receive

HEADER = b"\x00\x00\x00\x18ftypisom" + bytes(4)


async def chunks(*parts):
    for part in parts:
        if isinstance(part, BaseException):
            raise part
        yield part


class TransferTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    async def test_split_header_and_parallel_uploads(self):
        async def send(data):
            return await receive(self.root, ".mp4", chunks(data[:2], data[2:-4], data[-4:]),
                                 len(data), len(data))
        payloads = [HEADER + bytes(1048576), HEADER + b"another"]
        paths = await asyncio.gather(*(send(p) for p in payloads))
        self.assertEqual([p.read_bytes() for p in paths], payloads)

    async def test_rejection_cleans_up(self):
        for data, size, status in [(HEADER, 50, 413), (HEADER, 17, 400), (b"", 0, 400),
                                   (bytes(18), None, 400), (HEADER + bytes(18), None, 413)]:
            with self.assertRaises(HTTPException) as error:
                await receive(self.root, ".mp4", chunks(data), 32, size)
            self.assertEqual(error.exception.status_code, status)
            self.assertFalse(list(self.root.iterdir()))

    async def test_interruption_after_disk_write(self):
        for error in [ConnectionError(), asyncio.CancelledError()]:
            with self.assertRaises(type(error)):
                await receive(self.root, ".mp4", chunks(HEADER, bytes(1048576), error), 2000000, None)
            self.assertFalse(list(self.root.iterdir()))
