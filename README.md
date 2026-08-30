# BusGuard

Edge AI video platform for a school bus: **Ingest → Process → Inference → Output**.

Runs the three use cases against **mock analog / file / RTSP inputs**. Inference is a plugin: keep `backend: mock` for software tests, then drop your company chip into `ChipBackend`.

| Use case | What it does | Mock source |
|---|---|---|
| **Student Safety** | Activity / gesture on 8 interior cameras. Flags standing and aggressive motion. | Live YUV analog scenes |
| **Edge Reviewing** | On a stop-arm event, decode Camera 9 (720p), detect + track vehicles, flag a pass. | Procedural “recorded file” |
| **ALPR** | Vehicle → plate → OCR on cameras 10–11. | Live RTSP-style scenes |

## Run

```bash
python3 -m pip install -e ".[dev]"
python3 -m bus_vision serve          # dashboard at http://127.0.0.1:8080
python3 -m bus_vision tick --stop-arm
python3 -m bus_vision generate-mocks # optional H.264 clips under mocks/
pytest
```

On the dashboard:

- Interior mosaic updates from the 8 analog mocks (cam 3 stands, cam 7 scuffles on a 20s loop).
- **Trigger stop-arm (pass)** runs Edge Reviewing on a vehicle that crosses the arm.
- **Trigger stop-arm (clean)** uses a vehicle that stops short — no violation.
- ALPR reads `BUS-104` / `KID-22` from the two mock RTSP streams.

## Plug in your company chip

Nothing in this repo talks to a specific NPU vendor. Implement `src/bus_vision/inference/chip.py` (`ChipBackend.infer`) with your SDK, then:

```yaml
inference:
  backend: chip
  chip:
    # whatever your driver needs — device path, weight files, etc.
    device: /dev/your-npu
```

Model input sizes stay under `inference.models` (width / height / format only). Heads the rest of the platform already expects:

- `activity` → `seated | standing | aggressive`
- `vehicle` → `vehicle`
- `plate` → `plate`
- `ocr` → `plate_text` with `extras.text`

`decode_detections()` in `chip.py` is an optional helper if your runtime emits Nx6 boxes.

## Plug in real cameras

In `config/default.yaml`, set `mock: false` per camera:

- Analog / MIPI: `ingest: analog`, `device: /dev/video0` (V4L2).
- Stop-arm clip: `ingest: file`, `path: /data/cam9.mp4`.
- ALPR: `ingest: rtsp`, `uri: rtsp://x.x.x.x/stream`.

## Layout

```
src/bus_vision/
  ingest/       analog YUV, file decode, RTSP, mock scenes
  process/      YUV↔BGR, letterbox / format for the NPU
  inference/    backend protocol, mock, ChipBackend stub
  usecases/     student safety, edge reviewing, ALPR
  output/       event store
  runtime.py    orchestrator (all 11 cameras)
  api.py        FastAPI + dashboard
```
