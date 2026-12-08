from __future__ import annotations

import json
from dataclasses import replace
from typing import Any
from urllib import request

from .image_codec import decode_array, encode_array
from .schemas import RGBDRequest


class YoloeGroundingClient:
    def __init__(self, config: dict[str, Any]):
        self.base_url = str(config.get("base_url", "http://127.0.0.1:8089"))
        self.detect_endpoint = str(config.get("detect_endpoint", "/detect"))
        self.timeout_s = float(config.get("timeout_s", 10.0))

    @property
    def detect_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.detect_endpoint.lstrip('/')}"

    def ground(self, rgbd: RGBDRequest, target_queries: list[str]) -> RGBDRequest:
        camera = rgbd.camera_info
        payload = {
            "target_queries": target_queries,
            "rgbd": {
                "timestamp": rgbd.timestamp,
                "camera_info": {
                    "frame_id": camera.frame_id,
                    "width": camera.width,
                    "height": camera.height,
                    "fx": camera.fx,
                    "fy": camera.fy,
                    "cx": camera.cx,
                    "cy": camera.cy,
                    "depth_scale": camera.depth_scale,
                },
                "rgb": encode_array(rgbd.rgb),
                "depth": encode_array(rgbd.depth),
            },
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            self.detect_url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with request.urlopen(req, timeout=self.timeout_s) as response:  # nosec B310 - configured LAN service
                data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"YOLOE grounding service request failed: {exc}") from exc
        if data.get("ok") is False:
            raise RuntimeError(str(data.get("error", "YOLOE grounding failed")))
        masks = dict(rgbd.masks)
        metadata = dict(rgbd.detection_metadata)
        for name, detection in dict(data.get("detections", {})).items():
            if not detection.get("accepted", False) or not isinstance(detection.get("mask"), dict):
                continue
            masks[str(name)] = decode_array(detection["mask"])
            item = {key: value for key, value in detection.items() if key != "mask"}
            metadata[str(name)] = item
        return replace(rgbd, masks=masks, detection_metadata=metadata)
