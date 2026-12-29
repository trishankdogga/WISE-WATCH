# Large CCTV archives and detector fine-tuning

## Choose the scan

In **Your videos**, leave **Adaptive scan** unchecked for the standard scan. Use it when an incident may be brief, distant, poorly lit, or important enough to review in detail. The configured upload rate is 8 FPS. The decoder uses integer frame steps so the actual sampling frequency depends on source FPS.

Check **Adaptive scan** for an initial pass over mostly empty recordings. It only changes uploaded recordings. The server groups up to four candidate frames in video order, checks small grayscale previews for motion and retains the whole batch containing a change. It scans densely at the start, for two seconds after motion and for four seconds after a detection. During quiet periods it checks roughly one candidate per second. With the bundled YOLO26s or YOLO26m it loads a shared YOLO26n on demand for quiet checks. If the main model is already nano, custom, incompatible, or the scout cannot load, the main model handles both modes. The tracker stays with the recording. A second model can increase memory consumption and cold-start latency.

The server publishes the basic sighting before background YOLOE tagging in adaptive mode. Each upload can have up to eight pending crops. The worker waits at capacity and drains pending work before reporting completion. Tags can lag behind initial results. Plate OCR still runs in the frame pipeline. CLIP indexing is independent. GET /api/videos exposes scan.candidates, scan.checked and scan.quiet_checks for adaptive jobs in the current process. Standard or previously reloaded jobs return null for scan.

Quiet sampling can miss short or low-contrast events. Rain, trees and crowds can keep full scanning active. This optimization reduces selected detector calls, while the decoder still reads the video. Use the original file for verification. Avoid relying on automatic fall or running flags as ground truth.

## Import a folder

Use the full Python server with a persistent data volume. Set your own credentials. In the project virtual environment run the following from the repository root, replacing the folder and account. Keep the journal outside the repository and video folder.

```bash
python scripts/bulk_upload.py /archive/gate --user operator --journal /archive/gate-jobs.jsonl --adaptive
```

Omit `--adaptive` for standard scans. Add `--server https://your-wisewatch-host` for remote imports. The script prompts for the password, processes only directly contained supported files, streams each once, and waits for indexing before sending the next. It stops on errors. Reusing the journal skips completed files by server, account, mode, absolute path, byte size and modification time. This is a convenience check, not content verification. Protect the journal because it includes local paths. Use a new journal when rebuilding the database. Run one importer per journal.

- If a POST times out, inspect **Your videos** before resending. Move any already accepted recording out of the input folder. The journal cannot recover individual byte offsets or guarantee exactly-once ingestion. Verify results after a server restart. The server does not resume interrupted indexing.
- The default limit is 800 MiB **per file**. Check `uploads.max_mb`, reverse proxy limits, free disk and retention before increasing it. Budget for originals, snapshots, database growth and concurrent transfers. Uploads persist separately from live retention.
- For large NVR exports, process close to storage. Prefer camera-native segments, or split a copy at keyframes without re-encoding. For a compatible MP4 with one video track, try the command below in a fresh directory. Keep originals, camera IDs and start times in a separate manifest. Segment lengths vary with keyframes. This application estimates upload timestamps from import time and duration. Tracks restart at segment boundaries, so review adjacent clips.
- For unreliable networks, a future upgrade is a [tus server](https://tus.io/protocols/resumable-upload) with authenticated upload IDs, offset checks, expiry and final integrity verification. The current streaming endpoint accepts one HTTP request per file. Do not send arbitrary byte chunks as separate videos.

```bash
ffmpeg -i source.mp4 -map 0:v:0 -c copy -f segment -segment_time 300 -reset_timestamps 1 gate_%05d.mp4
```

This example creates video-only working copies. Check every segment size. At 8 Mb/s, five minutes is about 300 MB before overhead. Transfer alone takes at least 22.2 hours for 1 decimal TB on a 100 Mb/s link.

## Measure before tuning

```bash
python scripts/bench_archive.py --weights medium --seconds 30 --video samples/courtyard.mp4
```

This CPU comparison warms the models and uses a separate temporary database for each run. It measures the recording pipeline with detection, tracking and snapshot writes, excluding HTTP, secondary tagging, plate reading and CLIP. The synthetic blank clip is a best case. Run several repetitions on real clips from each camera, including day, night, distant objects and crowds. For full-system timing also measure transfer MB/s, time to first searchable event, time to last tag, video hours indexed per wall hour, and live-camera latency under load. Compare missed incidents against human labels. Duplicate track IDs can inflate sighting counts.

### Initial CPU comparison

One warm-model run on a 2-vCPU, 4 GB Vercel Sandbox with YOLO26s at 640 and YOLO26n for quiet probes gave the following results. Each sample covers the first 10 seconds. The courtyard check includes a frame on the 10-second boundary. Other sandbox work overlapped part of this experiment. Treat the wall times as illustrative.

| Recording | Standard frames | Adaptive frames | Standard seconds | Adaptive seconds | Sightings in both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic blank image repeated | 80 | 27 | 10.72 | 3.13 | 0 |
| Bundled courtyard | 101 | 101 | 18.41 | 18.57 | 11 |

On the courtyard clip the first sighting took 0.72 seconds in standard mode and 0.73 seconds in adaptive mode. Equal counts do not establish equal recall. These timings exclude file transfer and the optional secondary models.

## Fine-tune the detector

1. Start with the bundled YOLO26n at 640 pixels as a speed baseline and compare YOLO26s on identical data. Use only recordings and datasets you are authorized to train on. Keep private video, labels, checkpoints and credentials out of public Git.
2. Label full frames, including small and partially hidden objects. Include difficult negatives such as reflections, empty lots, headlight glare and shadows. Remove near-duplicates. Annotate all target objects even when combining sources. Keep a consistent label map and use WiseWatch class names, e.g. `motorcycle` and `person`. Preserve examples of all classes you need. A two-class head cannot return the other ten configured classes.
3. Split by camera, original recording and date before sampling frames. Keep a completely separate test set. For each image store a matching text file with one row per box, `class_id x_center y_center width height`, coordinates normalized to 0–1. Example dataset YAML for a two-class experiment follows.

```yaml
path: /datasets/authorized-cctv
train: images/train
val: images/val
test: images/test
names: [person, motorcycle]
```

Use the project's Ultralytics version in a separate training environment. The following is a starting experiment on GPU 0. Reduce batch size if needed. Change the device to cpu for a small smoke test. Use the actual run directory printed by the trainer.

```bash
yolo detect train model=models/yolo26n.pt data=/datasets/cctv.yaml imgsz=640 epochs=50 patience=10 batch=8 device=0 seed=42 project=runs/cctv name=nano
yolo detect val model=runs/cctv/nano/weights/best.pt data=/datasets/cctv.yaml split=test imgsz=640 device=0
```

4. Compare per-class precision, recall, mAP50-95, false alarms per camera-hour, missed short events, peak memory and latency against the original weights. Tune confidence on validation footage only. Try 960 pixels for small objects and benchmark its cost. Check the full tracking pipeline too. Bounding-box training alone does not train the running or fall rules, OCR or CLIP.
5. Copy trusted candidate weights into a local, untracked model directory. Set `model.weights` in config.yaml to the relative path, align `model.classes` and `class_confidence`, and restart. The browser ONNX model is separate. A custom detector uses the same weights for quiet probes. Roll back by restoring the old settings and restarting. Keep the old model files until the comparison is complete.

[Ultralytics training](https://docs.ultralytics.com/modes/train/) · [Validation](https://docs.ultralytics.com/modes/val/) · [YOLO26](https://docs.ultralytics.com/models/yolo26/)
