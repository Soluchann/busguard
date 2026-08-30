from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bus_vision.config import load_config
from bus_vision.runtime import Orchestrator

WEB = Path(__file__).resolve().parent / "web"


class StopArmRequest(BaseModel):
    scenario: str = "violation"


def create_app(config_path: str | None = None) -> FastAPI:
    cfg = load_config(config_path)
    orch = Orchestrator(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        orch.start()
        app.state.orch = orch
        try:
            yield
        finally:
            orch.stop()

    app = FastAPI(title="BusGuard", version="0.1.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (WEB / "index.html").read_text()

    @app.get("/api/state")
    def state() -> dict:
        return orch.snapshot()

    @app.get("/api/cameras/{camera_id}/jpeg")
    def camera_jpeg(camera_id: str) -> Response:
        data = orch.jpeg_for(camera_id)
        if not data:
            raise HTTPException(404, "no frame yet")
        return Response(content=data, media_type="image/jpeg")

    @app.post("/api/stop-arm")
    def stop_arm(body: StopArmRequest | None = None) -> dict:
        scenario = (body.scenario if body else "violation") or "violation"
        if scenario not in ("violation", "clean"):
            raise HTTPException(400, "scenario must be 'violation' or 'clean'")
        return orch.trigger_stop_arm(scenario)

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


app = create_app()
