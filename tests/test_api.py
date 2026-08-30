from __future__ import annotations

import time

from fastapi.testclient import TestClient

from bus_vision.api import create_app


def test_api_state_and_stop_arm():
    app = create_app()
    with TestClient(app) as client:
        time.sleep(0.8)
        state = client.get("/api/state").json()
        assert state["bus_id"] == "BUS-001"
        assert len(state["cameras"]) == 11
        html = client.get("/")
        assert html.status_code == 200
        assert "BUSGUARD" in html.text
        triggered = client.post("/api/stop-arm", json={"scenario": "violation"}).json()
        assert triggered["ok"] is True
        jpeg = client.get("/api/cameras/cam_1/jpeg")
        assert jpeg.status_code == 200
        assert jpeg.headers["content-type"] == "image/jpeg"
        assert len(jpeg.content) > 500
