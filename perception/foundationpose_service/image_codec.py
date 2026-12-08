from __future__ import annotations

import base64
import io
import zlib
from typing import Any


ARRAY_ENCODING = "npy.zlib.base64"


def encode_array(array: Any) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - service runtime requires numpy
        raise RuntimeError("RGB-D array encoding requires numpy") from exc
    value = np.asarray(array)
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    compressed = zlib.compress(buffer.getvalue())
    return {
        "encoding": ARRAY_ENCODING,
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def decode_array(payload: dict[str, Any]):
    if payload.get("encoding") != ARRAY_ENCODING:
        raise ValueError(f"unsupported array encoding: {payload.get('encoding')}")
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - service runtime requires numpy
        raise RuntimeError("FoundationPose service RGB-D decoding requires numpy") from exc

    compressed = base64.b64decode(str(payload.get("data", "")).encode("ascii"))
    raw = zlib.decompress(compressed)
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    expected_shape = payload.get("shape")
    if expected_shape is not None and list(array.shape) != list(expected_shape):
        raise ValueError(f"array shape mismatch: decoded={list(array.shape)} expected={expected_shape}")
    return array
