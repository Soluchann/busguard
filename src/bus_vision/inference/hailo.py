"""HailoRT backend.

This is the production swap-in. It is structured around Hailo's VDevice /
InferVStreams API so you only need HEF paths in config and the `hailo_platform`
wheel on the box.

Until those are present, `build_backend()` will raise a clear error if
`inference.backend: hailo` is set.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from bus_vision.config import AppConfig
from bus_vision.inference.backend import InferenceBackend
from bus_vision.types import Detection, Frame, InferenceResult


class HailoBackend(InferenceBackend):
    name = "hailo"

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__(cfg)
        try:
            from hailo_platform import (  # type: ignore
                HEF,
                ConfigureParams,
                FormatType,
                HailoStreamInterface,
                InferVStreams,
                InputVStreamParams,
                OutputVStreamParams,
                VDevice,
            )
        except ImportError as exc:
            raise RuntimeError(
                "inference.backend is 'hailo' but hailo_platform is not installed. "
                "Install HailoRT + the Python wheel on the device, point "
                "inference.hailo.models.*.hef at your HEFs, then restart."
            ) from exc

        self._HEF = HEF
        self._ConfigureParams = ConfigureParams
        self._FormatType = FormatType
        self._HailoStreamInterface = HailoStreamInterface
        self._InferVStreams = InferVStreams
        self._InputVStreamParams = InputVStreamParams
        self._OutputVStreamParams = OutputVStreamParams
        self._VDevice = VDevice

        self._target = VDevice()
        self._networks: dict[str, object] = {}
        self._params: dict[str, object] = {}

        for model_id, spec in cfg.inference.hailo.models.items():
            if not spec.hef:
                continue
            path = Path(spec.hef)
            if not path.exists():
                raise FileNotFoundError(f"Hailo HEF for {model_id} not found: {path}")
            hef = HEF(str(path))
            configure_params = ConfigureParams.create_from_hef(
                hef, interface=HailoStreamInterface.PCIe
            )
            network_group = self._target.configure(hef, configure_params)[0]
            self._networks[model_id] = network_group
            self._params[model_id] = network_group.create_params()

    def infer(self, model_id: str, frame: Frame, tensor: np.ndarray) -> InferenceResult:
        network_group = self._networks[model_id]
        t0 = time.perf_counter()
        input_params = self._InputVStreamParams.make(
            network_group, format_type=self._FormatType.UINT8
        )
        output_params = self._OutputVStreamParams.make(
            network_group, format_type=self._FormatType.FLOAT32
        )
        with network_group.activate(self._params[model_id]):
            with self._InferVStreams(network_group, input_params, output_params) as infer:
                names = list(infer.get_input_vstream_infos())
                key = names[0].name if names else "input"
                batch = np.expand_dims(tensor, axis=0)
                raw = infer.infer({key: batch})
        dets = decode_hailo_detections(model_id, raw, tensor.shape)
        ms = (time.perf_counter() - t0) * 1000
        return InferenceResult(
            model_id=model_id,
            camera_id=frame.camera_id,
            timestamp=frame.timestamp,
            detections=dets,
            latency_ms=ms,
        )

    def close(self) -> None:
        target = getattr(self, "_target", None)
        if target is not None:
            try:
                target.release()
            except Exception:
                pass


def decode_hailo_detections(
    model_id: str,
    raw: dict,
    tensor_shape: tuple[int, ...],
) -> list[Detection]:
    """Map Hailo output tensors to Detection objects.

    HEF post-processing varies by compiled network (NMS on-chip vs raw heads).
    Adjust this function to match your compiled models. The expected contract
    for the rest of the platform:

      activity → labels seated|standing|aggressive, xyxy
      vehicle  → label vehicle, xyxy
      plate    → label plate, xyxy
      ocr      → label plate_text, extras.text
    """
    # Default: if the HEF already emits Nx6 (x1,y1,x2,y2,score,class) arrays.
    dets: list[Detection] = []
    arrays = list(raw.values()) if isinstance(raw, dict) else [raw]
    class_names = {
        "activity": ["seated", "standing", "aggressive"],
        "vehicle": ["vehicle"],
        "plate": ["plate"],
        "ocr": ["plate_text"],
    }.get(model_id, ["object"])
    for arr in arrays:
        npy = np.asarray(arr)
        if npy.ndim == 3:
            npy = npy.reshape(-1, npy.shape[-1])
        if npy.ndim != 2 or npy.shape[-1] < 5:
            continue
        for row in npy:
            x1, y1, x2, y2, score = (float(v) for v in row[:5])
            if score < 0.4:
                continue
            cls = int(row[5]) if npy.shape[-1] > 5 else 0
            label = class_names[cls] if cls < len(class_names) else class_names[0]
            extras = {}
            if model_id == "ocr" and npy.shape[-1] > 6:
                extras["text"] = _decode_ocr_codes(row[6:])
            dets.append(
                Detection(
                    label=label,
                    confidence=float(score),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    extras=extras,
                )
            )
    return dets


def _decode_ocr_codes(codes: np.ndarray) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
    chars: list[str] = []
    for c in codes:
        i = int(c)
        if 0 <= i < len(alphabet):
            chars.append(alphabet[i])
    return "".join(chars)
