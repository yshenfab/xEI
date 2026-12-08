"""Video keyframe extraction for photogrammetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class FrameRecord:
    source_index: int
    output_name: str
    timestamp_s: float
    sharpness: float
    brightness: float
    frame_difference: Optional[float]


@dataclass
class ExtractionReport:
    video_path: str
    image_dir: str
    opened: bool
    source_frame_count: int
    source_fps: float
    source_width: int
    source_height: int
    sampled_frame_count: int
    accepted_frame_count: int
    written_frame_count: int
    rejected_blurry: int
    rejected_brightness: int
    rejected_duplicate: int
    target_fps: float
    min_sharpness: float
    min_frame_difference: float
    frames: List[FrameRecord]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["frames"] = [asdict(frame) for frame in self.frames]
        return data


def require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for video extraction. Install it with "
            "`python3 -m pip install opencv-python-headless`."
        ) from exc
    return cv2


def _laplacian_variance(gray: np.ndarray, cv2) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _frame_difference(gray_small: np.ndarray, previous_gray_small: Optional[np.ndarray]) -> Optional[float]:
    if previous_gray_small is None:
        return None
    return float(np.mean(np.abs(gray_small.astype(np.float32) - previous_gray_small.astype(np.float32))))


def _evenly_spaced(records: Sequence[FrameRecord], max_count: int) -> List[FrameRecord]:
    if max_count <= 0 or len(records) <= max_count:
        return list(records)
    indices = np.linspace(0, len(records) - 1, max_count).round().astype(int)
    selected = []
    seen = set()
    for index in indices:
        if int(index) in seen:
            continue
        seen.add(int(index))
        selected.append(records[int(index)])
    return selected


def make_contact_sheet(image_paths: Sequence[Path], output_path: Path, columns: int = 5, thumb_size: int = 220) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    if not image_paths:
        return
    thumbs = []
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((thumb_size, thumb_size))
        tile = Image.new("RGB", (thumb_size, thumb_size + 28), "white")
        tile.paste(image, ((thumb_size - image.width) // 2, 0))
        draw = ImageDraw.Draw(tile)
        draw.text((6, thumb_size + 8), image_path.name, fill=(0, 0, 0))
        thumbs.append(tile)
    rows = int(np.ceil(len(thumbs) / float(columns)))
    sheet = Image.new("RGB", (columns * thumb_size, rows * (thumb_size + 28)), (245, 245, 245))
    for index, tile in enumerate(thumbs):
        x = (index % columns) * thumb_size
        y = (index // columns) * (thumb_size + 28)
        sheet.paste(tile, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def extract_keyframes(
    video_path: Path,
    image_dir: Path,
    target_fps: float = 3.0,
    max_frames: int = 160,
    min_frames: int = 40,
    min_sharpness: float = 80.0,
    min_frame_difference: float = 3.5,
    min_brightness: float = 18.0,
    max_brightness: float = 238.0,
    image_quality: int = 92,
) -> ExtractionReport:
    """Extract sharp, non-duplicate frames from a phone video."""

    cv2 = require_cv2()
    image_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    opened = bool(capture.isOpened())
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    source_fps = float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0

    if not opened:
        raise RuntimeError("Could not open video: %s" % video_path)
    if source_fps <= 0:
        source_fps = 30.0
    sample_stride = max(1, int(round(source_fps / max(target_fps, 0.1))))

    sampled = 0
    rejected_blurry = 0
    rejected_brightness = 0
    rejected_duplicate = 0
    accepted_temp = []
    previous_gray_small = None
    frame_index = 0

    while True:
        ok, frame_bgr = capture.read()
        if not ok:
            break
        if frame_index % sample_stride != 0:
            frame_index += 1
            continue
        sampled += 1
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = _laplacian_variance(gray, cv2)
        brightness = float(np.mean(gray))
        if sharpness < min_sharpness:
            rejected_blurry += 1
            frame_index += 1
            continue
        if brightness < min_brightness or brightness > max_brightness:
            rejected_brightness += 1
            frame_index += 1
            continue
        gray_small = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        difference = _frame_difference(gray_small, previous_gray_small)
        if difference is not None and difference < min_frame_difference:
            rejected_duplicate += 1
            frame_index += 1
            continue
        output_name = "image_%05d.jpg" % len(accepted_temp)
        accepted_temp.append(
            (
                FrameRecord(
                    source_index=frame_index,
                    output_name=output_name,
                    timestamp_s=float(frame_index / source_fps),
                    sharpness=sharpness,
                    brightness=brightness,
                    frame_difference=difference,
                ),
                frame_bgr,
                gray_small,
            )
        )
        previous_gray_small = gray_small
        frame_index += 1
    capture.release()

    selected_records = _evenly_spaced([item[0] for item in accepted_temp], max_frames)
    selected_names = set(record.output_name for record in selected_records)
    written_records = []
    written_paths = []
    for record, frame_bgr, _gray_small in accepted_temp:
        if record.output_name not in selected_names:
            continue
        new_name = "image_%05d.jpg" % len(written_records)
        record.output_name = new_name
        image_path = image_dir / new_name
        cv2.imwrite(str(image_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(image_quality)])
        written_records.append(record)
        written_paths.append(image_path)

    if len(written_records) < min_frames:
        raise RuntimeError(
            "Only %d usable frames were extracted, below --min-frames=%d. "
            "Try lowering --min-sharpness/--min-frame-difference or record a longer, slower video."
            % (len(written_records), min_frames)
        )

    make_contact_sheet(written_paths[: min(50, len(written_paths))], image_dir.parent / "frames_contact_sheet.jpg")

    return ExtractionReport(
        video_path=str(video_path),
        image_dir=str(image_dir),
        opened=opened,
        source_frame_count=source_frame_count,
        source_fps=source_fps,
        source_width=source_width,
        source_height=source_height,
        sampled_frame_count=sampled,
        accepted_frame_count=len(accepted_temp),
        written_frame_count=len(written_records),
        rejected_blurry=rejected_blurry,
        rejected_brightness=rejected_brightness,
        rejected_duplicate=rejected_duplicate,
        target_fps=target_fps,
        min_sharpness=min_sharpness,
        min_frame_difference=min_frame_difference,
        frames=written_records,
    )
