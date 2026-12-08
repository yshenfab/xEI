from __future__ import annotations

import base64
import io
import zlib
from typing import Any

from core.perception.world_grounding.schemas import CameraInfo, RGBDFrame


ARRAY_ENCODING = "npy.zlib.base64"


def rgbd_frame_to_payload(frame: RGBDFrame) -> dict[str, Any]:
    payload = {
        "timestamp": frame.timestamp,
        "camera_info": camera_info_to_payload(frame.camera_info),
        "rgb": array_to_payload(frame.rgb),
        "depth": array_to_payload(frame.depth),
    }
    if getattr(frame, "masks", None):
        payload["masks"] = {
            str(name): array_to_payload(mask)
            for name, mask in frame.masks.items()
        }
    if getattr(frame, "detection_metadata", None):
        payload["detection_metadata"] = {
            str(name): dict(metadata)
            for name, metadata in frame.detection_metadata.items()
            if isinstance(metadata, dict)
        }
    return payload


def camera_info_to_payload(camera_info: CameraInfo) -> dict[str, Any]:
    return {
        "frame_id": camera_info.frame_id,
        "width": camera_info.width,
        "height": camera_info.height,
        "fx": camera_info.fx,
        "fy": camera_info.fy,
        "cx": camera_info.cx,
        "cy": camera_info.cy,
        "depth_scale": camera_info.depth_scale,
    }


def array_to_payload(array: Any) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - numpy is expected for RGB-D runtime
        raise RuntimeError("RGB-D payload encoding requires numpy") from exc

    np_array = np.asarray(array)
    buffer = io.BytesIO()
    np.save(buffer, np_array, allow_pickle=False)
    compressed = zlib.compress(buffer.getvalue())
    return {
        "encoding": ARRAY_ENCODING,
        "dtype": str(np_array.dtype),
        "shape": list(np_array.shape),
        "data": base64.b64encode(compressed).decode("ascii"),
    }
