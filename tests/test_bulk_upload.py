import httpx
import pytest
from scripts import bulk_upload


def test_archive_checkpoint_and_filename(tmp_path, monkeypatch):
    video = tmp_path / "గేటు 1.mp4"
    video.write_bytes(b"a" * 1200000)
    journal = tmp_path / "jobs.jsonl"
    posts = []
    def respond(req):
        if req.url.path == "/login":
            return httpx.Response(200, json={"ok": True})
        if req.url.path == "/api/videos/raw":
            posts.append(req.url)
            assert req.url.params["scan"] == "adaptive"
            assert req.headers["X-Video-Name"] == bulk_upload.quote(video.name)
            assert req.read() == video.read_bytes()
            return httpx.Response(200, json={"state": "reading", "id": "up2"})
        assert req.url.path == "/api/videos"
        return httpx.Response(200, json=[{"id": "up2", "state": "done", "events": 3}])
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setattr(bulk_upload.time, "sleep", lambda _: None)
    monkeypatch.setattr(bulk_upload.getpass, "getpass", lambda: "dummy")
    monkeypatch.setattr("sys.argv", ["bulk_upload", str(tmp_path), "--user", "tester", "--adaptive",
                                    "--journal", str(journal)])
    bulk_upload.main()
    bulk_upload.main()
    assert len(posts) == 1 and len(journal.read_text().splitlines()) == 1


def test_no_replay_after_failed_post(tmp_path):
    video = tmp_path / "gate.mp4"
    video.write_bytes(b"abc")
    calls = []
    def fail(req):
        calls.append(req.url)
        return httpx.Response(429)
    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(fail)) as c:
        with pytest.raises(httpx.HTTPStatusError):
            bulk_upload.upload(c, video, False)
    assert len(calls) == 1
