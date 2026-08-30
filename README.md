# BusGuard

Edge AI video platform for a school bus: **Ingest → Process → Inference (Hailo) → Output**.

This repo is the software side. Cameras and the Hailo chip plug in later. Today it runs the three use cases against **mock analog / file / RTSP inputs** so the pipelines can be tested without hardware.

| Use case | What it does | Mock source |
|---|---|---|
| **Student Safety** | Activity / gesture on 8 interior cameras. Flags standing and aggressive motion. | Live YUV analog scenes |
| **Edge Reviewing** | On a stop-arm event, decode Camera 9 (720p), detect + track vehicles, flag a pass. | Procedural “recorded file” |
| **ALPR** | Vehicle → plate → OCR on cameras 10–11. | Live RTSP-style scenes |

Inference is a swap: `inference.backend: mock` (default) or `hailo`.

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

## Plug in your Hailo chip

1. Install HailoRT and the `hailo_platform` Python wheel on the box.
2. Copy HEFs onto the device and point at them in `config/default.yaml`:

```yaml
inference:
  backend: hailo
  hailo:
    models:
      activity: { hef: /opt/hailo/hefs/activity.hef, width: 640, height: 640, format: rgb }
      vehicle:  { hef: /opt/hailo/hefs/vehicle.hef,  width: 640, height: 640, format: rgb }
      plate:    { hef: /opt/hailo/hefs/plate.hef,    width: 640, height: 640, format: rgb }
      ocr:      { hef: /opt/hailo/hefs/ocr.hef,      width: 256, height: 64,  format: gray }
```

3. HEF outputs are mapped in `src/bus_vision/inference/hailo.py` (`decode_hailo_detections`). Adjust that function to match your compiled heads. The rest of the platform already expects:

   - `activity` → `seated | standing | aggressive`
   - `vehicle` → `vehicle`
   - `plate` → `plate`
   - `ocr` → `plate_text` with `extras.text`

## Plug in real cameras

In `config/default.yaml`, set `mock: false` per camera:

- Analog / MIPI: `ingest: analog`, `device: /dev/video0` (V4L2).
- Stop-arm clip: `ingest: file`, `path: /data/cam9.mp4`.
- ALPR: `ingest: rtsp`, `uri: rtsp://x.x.x.x/stream`.

## Layout

```
src/bus_vision/
  ingest/       analog YUV, file decode, RTSP, mock scenes
  process/      YUV↔BGR, letterbox / format for Hailo
  inference/    backend protocol, mock Hailo, HailoRT stub
  usecases/     student safety, edge reviewing, ALPR
  output/       event store
  runtime.py    orchestrator (all 11 cameras)
  api.py        FastAPI + dashboard
```
