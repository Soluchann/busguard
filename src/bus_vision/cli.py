from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bus_vision.config import load_config
from bus_vision.ingest.scenes import alpr_plate_for, render_alpr, render_interior, render_stop_arm


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bus-vision")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="run the dashboard and pipelines")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--config", default=None)

    gen = sub.add_parser("generate-mocks", help="write sample H.264 clips under mocks/")
    gen.add_argument("--out", default="mocks")

    once = sub.add_parser("tick", help="run a few pipeline ticks and print events (no UI)")
    once.add_argument("--seconds", type=float, default=3.0)
    once.add_argument("--stop-arm", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        return _serve(args.host, args.port, args.config)
    if args.cmd == "generate-mocks":
        return _generate(Path(args.out))
    if args.cmd == "tick":
        return _tick(args.seconds, args.stop_arm)
    return 1


def _serve(host: str, port: int, config: str | None) -> int:
    import uvicorn

    from bus_vision.api import create_app

    uvicorn.run(create_app(config), host=host, port=port, log_level="info")
    return 0


def _generate(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    _write_clip(out / "stop_arm_pass.mp4", 1280, 720, 15, 6.0, lambda t: render_stop_arm(t, 1280, 720, violation=True))
    _write_clip(out / "stop_arm_clean.mp4", 1280, 720, 15, 6.0, lambda t: render_stop_arm(t, 1280, 720, violation=False))
    _write_clip(
        out / "alpr_cam_10.mp4",
        1280,
        720,
        10,
        8.0,
        lambda t: render_alpr("cam_10", t, 1280, 720, alpr_plate_for("cam_10")),
    )
    _write_clip(
        out / "alpr_cam_11.mp4",
        1280,
        720,
        10,
        8.0,
        lambda t: render_alpr("cam_11", t, 1280, 720, alpr_plate_for("cam_11")),
    )
    for i in range(1, 9):
        cam = f"cam_{i}"
        _write_clip(
            out / f"interior_{cam}.mp4",
            640,
            360,
            10,
            4.0,
            lambda t, c=cam: render_interior(c, t, 640, 360),
        )
    print(f"wrote mock clips to {out}")
    return 0


def _write_clip(path: Path, w: int, h: int, fps: int, duration: float, render) -> None:
    # Prefer ffmpeg (real H.264) when available; fall back to mp4v.
    import shutil
    import subprocess
    import numpy as np

    n = int(duration * fps)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            str(path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for i in range(n):
            frame = render(i / fps)
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        proc.wait()
        return

    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(n):
        writer.write(render(i / fps))
    writer.release()


def _tick(seconds: float, stop_arm: bool) -> int:
    import time

    from bus_vision.runtime import Orchestrator

    cfg = load_config()
    orch = Orchestrator(cfg)
    orch.start()
    if stop_arm:
        time.sleep(0.4)
        orch.trigger_stop_arm("violation")
    time.sleep(seconds)
    snap = orch.snapshot()
    orch.stop()
    print(f"backend={snap['backend']} cameras={len(snap['cameras'])}")
    print(f"events={len(snap['events'])} plates={len(snap['plates'])}")
    for ev in snap["events"][:12]:
        print(f"  [{ev['severity']}] {ev['use_case']} {ev['kind']}: {ev['message']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
