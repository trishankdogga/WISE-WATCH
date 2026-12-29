"""Stream a folder to WiseWatch, one recording at a time. No automatic POST retries."""
import argparse
import getpass
import json
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def upload(client, path, adaptive):
    headers = {"Content-Type": "application/octet-stream", "Content-Length": str(path.stat().st_size),
               "X-Video-Name": quote(path.name, safe="")}
    with path.open("rb") as stream:
        reply = client.post("/api/videos/raw", params={"scan": "adaptive" if adaptive else "standard"},
                            headers=headers, content=iter(lambda: stream.read(1024 * 1024), b""))
    info = reply.raise_for_status().json()
    print(f"{path.name} accepted as {info['id']}", flush=True)
    while info["state"] == "reading":
        time.sleep(5)
        videos = client.get("/api/videos").raise_for_status().json()
        info = next((v for v in videos if v["id"] == info["id"]), None)
        if not info:
            raise RuntimeError("Video disappeared. Check the dashboard before retrying.")
    if info["state"] != "done":
        raise RuntimeError(info.get("error") or "Analysis failed")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--user", required=True)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--journal", type=Path, required=True, help="Local JSONL record of completed files")
    args = parser.parse_args()
    url = urlsplit(args.server)
    if not (url.hostname and (url.scheme == "https" or
            (url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")))):
        parser.error("Use HTTPS for remote servers")
    paths = sorted(p for p in args.folder.iterdir() if p.is_file() and not p.is_symlink()
                   and p.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error("No supported recordings directly in this folder")
    completed = set()
    if args.journal.exists():
        with args.journal.open(encoding="utf-8") as history:
            for line in history:
                completed.add(tuple(json.loads(line)["key"]))
    with httpx.Client(base_url=args.server, timeout=120) as client, args.journal.open("a", encoding="utf-8") as log:
        client.post("/login", json={"username": args.user, "password": getpass.getpass()}).raise_for_status()
        for p in paths:
            st = p.stat()
            key = (args.server, args.user, args.adaptive, str(p.resolve()), st.st_size, st.st_mtime_ns)
            if key in completed:
                print("Already completed:", p.name)
                continue
            info = upload(client, p, args.adaptive)
            print(json.dumps({"key": key, "id": info["id"], "events": info["events"]}), file=log, flush=True)
            print(f"{p.name} indexed, {info['events']} sightings", flush=True)


if __name__ == "__main__":
    main()
