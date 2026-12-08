"""Command-line entry points for the two supported modeling pipelines."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from . import __version__
from .installer import run_install


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise RuntimeError(
                "Output directory is not empty. Use --overwrite or choose another: %s"
                % output_dir
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def run_reconstruct_object_capture(args: argparse.Namespace) -> int:
    from .object_capture_pipeline import run_object_capture_pipeline

    output_dir = Path(args.output_dir).expanduser().resolve()
    _prepare_output_dir(output_dir, args.overwrite)
    videos = [Path(path).expanduser().resolve() for path in args.video]
    photo_directories = [
        Path(path).expanduser().resolve() for path in args.photos_dir
    ]
    mat_manifest = Path(args.mat_manifest).expanduser().resolve()
    report: Dict[str, Any] = {
        "tool": "offline_object_modeling",
        "version": __version__,
        "backend": "apple_object_capture",
        "object_name": args.object_name,
        "videos": [str(path) for path in videos],
        "photo_directories": [str(path) for path in photo_directories],
        "mat_manifest": str(mat_manifest),
        "output_dir": str(output_dir),
        "status": "preparing_inputs",
    }
    _write_json(output_dir / "report.json", report)
    result = run_object_capture_pipeline(
        videos=videos,
        photo_directories=photo_directories,
        output_dir=output_dir,
        mat_manifest=mat_manifest,
        helper_source=Path(__file__).with_name("object_capture_helper.swift"),
        helper_binary=(
            Path(args.object_capture_bin).expanduser().resolve()
            if args.object_capture_bin
            else None
        ),
        detail=args.detail,
        target_fps=args.target_fps,
        max_frames_per_video=args.max_frames_per_video,
        min_frames_per_video=args.min_frames_per_video,
        min_total_images=args.min_total_images,
        min_sharpness=args.min_sharpness,
        min_frame_difference=args.min_frame_difference,
        min_brightness=args.min_brightness,
        max_brightness=args.max_brightness,
        image_quality=args.image_quality,
        crop_margin_mm=args.mat_crop_margin_mm,
        plane_exclusion_mm=args.mat_plane_exclusion_mm,
        z_abs_max_mm=args.mat_z_abs_max_mm,
        max_face_area_mm2=args.max_face_area_mm2,
        min_tagged_frames=args.mat_min_tagged_frames,
        pose_aware_keyframes=args.pose_aware_keyframes,
        keyframe_max_reprojection_error_px=args.keyframe_max_reprojection_error_px,
        sample_ordering=args.sample_ordering,
        feature_sensitivity=args.feature_sensitivity,
        object_masking=args.object_masking == "auto",
        min_tags_per_frame=args.mat_min_tags_per_frame,
        max_pnp_reprojection_error_px=args.mat_max_reprojection_error_px,
        registration_point_count=args.registration_points,
        prepare_only=args.prepare_only,
    )
    if result is None:
        report["status"] = "inputs_prepared"
        report["input_directory"] = str(output_dir / "object_capture_images")
        prepared_path = output_dir / "prepared_inputs.json"
        if prepared_path.is_file():
            report["prepared_inputs"] = json.loads(
                prepared_path.read_text(encoding="utf-8")
            )
        _write_json(output_dir / "report.json", report)
        print("Object Capture images prepared: %s" % report["input_directory"])
        return 0

    quality_status = result.quality.get("status", "warning")
    report["status"] = {
        "pass": "complete_object_capture",
        "warning": "complete_object_capture_with_quality_warning",
        "fail": "complete_object_capture_quality_failed",
    }.get(quality_status, "complete_object_capture_with_quality_warning")
    report["object_capture"] = result.to_dict()
    _write_json(output_dir / "report.json", report)
    print("Metric mesh: %s" % result.mesh_ply)
    print("Textured metric OBJ: %s" % result.textured_obj)
    print("Metric point cloud: %s" % result.clean_point_cloud)
    if result.registration_point_cloud:
        print("Registration point cloud: %s" % result.registration_point_cloud)
    print("Quality gate: %s" % quality_status)
    print("Report: %s" % (output_dir / "report.json"))
    return 0


def run_create_assisted_spec(args: argparse.Namespace) -> int:
    from .assisted_parametric import assisted_spec_example

    output = Path(args.output).expanduser().resolve()
    payload = assisted_spec_example(
        template_id=args.template,
        mat_manifest=str(Path(args.mat_manifest).expanduser().resolve()),
        object_name=args.object_name,
    )
    if output.exists() and not args.overwrite:
        raise RuntimeError("Output already exists. Use --overwrite: %s" % output)
    _write_json(output, payload)
    print("Assisted capture specification: %s" % output)
    return 0


def run_prepare_assisted_parametric(args: argparse.Namespace) -> int:
    from .assisted_parametric import prepare_assisted_session

    session = prepare_assisted_session(
        spec_path=Path(args.spec),
        session_dir=Path(args.session_dir),
        overwrite=args.overwrite,
    )
    print("Assisted session: %s" % (Path(args.session_dir).resolve() / "session.json"))
    for view in session["views"]:
        print(
            "  %s: manual contour required, approved=%s"
            % (
                view["id"],
                str(bool(view["approved"])).lower(),
            )
        )
    return 0


def run_review_assisted_parametric(args: argparse.Namespace) -> int:
    from .contour_review import serve_contour_review

    serve_contour_review(
        session_dir=Path(args.session_dir),
        host=args.host,
        port=args.port,
        open_browser=not args.no_open,
        exit_on_complete=not args.keep_serving,
    )
    if args.output_dir:
        from .assisted_parametric import (
            build_assisted_parametric_model,
            load_assisted_session,
        )

        session = load_assisted_session(Path(args.session_dir))
        if not session.get("review", {}).get("completed"):
            raise RuntimeError(
                "Manual annotation did not complete; mesh generation was not started"
            )
        report = build_assisted_parametric_model(
            session_dir=Path(args.session_dir),
            output_dir=Path(args.output_dir),
            overwrite=args.overwrite,
            registration_points=args.registration_points,
        )
        print(
            "Manual annotation complete; generated mesh: %s"
            % report["outputs"]["object_mesh"]
        )
        print(
            "Estimated dimensions: %s"
            % json.dumps(report["dimensions_mm"], ensure_ascii=False)
        )
    return 0


def run_build_assisted_parametric(args: argparse.Namespace) -> int:
    from .assisted_parametric import build_assisted_parametric_model

    report = build_assisted_parametric_model(
        session_dir=Path(args.session_dir),
        output_dir=Path(args.output_dir),
        overwrite=args.overwrite,
        registration_points=args.registration_points,
    )
    print("Parametric mesh: %s" % report["outputs"]["object_mesh"])
    print(
        "Estimated dimensions: %s"
        % json.dumps(report["dimensions_mm"], ensure_ascii=False)
    )
    print("Quality gate: %s" % report["quality"]["status"])
    print("Report: %s" % (Path(args.output_dir).resolve() / "report.json"))
    return 0


def run_calibrate_assisted_camera(args: argparse.Namespace) -> int:
    from .assisted_camera import estimate_assisted_camera_from_sessions

    report = estimate_assisted_camera_from_sessions(
        [Path(value) for value in args.session_dir],
        output_path=Path(args.output),
        update_sessions=not args.no_update_sessions,
        default_focal_length_35mm=args.default_focal_length_35mm,
    )
    print("Estimated camera report: %s" % Path(args.output).expanduser().resolve())
    for group in report["groups"]:
        print(
            "  %s: frames=%d, f35=%.3f mm, median PnP RMS=%.3f px, quality=%s"
            % (
                group["group_id"],
                int(group["frame_count"]),
                float(group["focal_length_35mm"]),
                float(group["pnp_reprojection_rms_px"]["median"]),
                group["quality"],
            )
        )
    return 0


def run_list_parametric_templates(args: argparse.Namespace) -> int:
    from .parametric_templates import TEMPLATES, template_catalog

    if args.template:
        key = str(args.template).strip().lower()
        if key not in TEMPLATES:
            raise ValueError(
                "Unknown template %r; choose one of: %s"
                % (args.template, ", ".join(sorted(TEMPLATES)))
            )
        payload = TEMPLATES[key].catalog_dict()
    else:
        payload = template_catalog()
    if args.output:
        output = Path(args.output).expanduser().resolve()
        _write_json(output, payload)
        print("Parametric template catalog: %s" % output)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def run_check(args: argparse.Namespace) -> int:
    status: Dict[str, Any] = {
        "tool": "offline_object_modeling",
        "version": __version__,
        "backend": args.backend,
        "opencv_available": False,
        "opencv_aruco_available": False,
        "numpy_available": True,
        "xcrun_path": shutil.which("xcrun"),
    }
    try:
        import cv2  # type: ignore

        status["opencv_available"] = True
        status["opencv_version"] = getattr(cv2, "__version__", "unknown")
        status["opencv_aruco_available"] = hasattr(cv2, "aruco")
    except Exception as exc:  # pragma: no cover - local dependency
        status["opencv_error"] = str(exc)
    if args.backend == "parametric":
        status["local_role"] = "deterministic_cpu_mesh_generation"
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if args.backend == "parametric":
        return 0
    return 0 if status["opencv_aruco_available"] and status["xcrun_path"] else 1


def _add_media_filter_arguments(
    parser: argparse.ArgumentParser,
    *,
    target_fps: float,
    max_frames: int,
    min_frames: int,
    min_sharpness: float,
    image_quality: int,
) -> None:
    parser.add_argument("--target-fps", type=float, default=target_fps)
    parser.add_argument("--max-frames-per-video", type=int, default=max_frames)
    parser.add_argument("--min-frames-per-video", type=int, default=min_frames)
    parser.add_argument("--min-sharpness", type=float, default=min_sharpness)
    parser.add_argument("--min-frame-difference", type=float, default=2.0)
    parser.add_argument("--min-brightness", type=float, default=18.0)
    parser.add_argument("--max-brightness", type=float, default=238.0)
    parser.add_argument("--image-quality", type=int, default=image_quality)


def _add_install_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "install", help="Install a verified model from either pipeline."
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--object-name", default=None)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--mesh-file", default="object_mesh.ply")
    parser.add_argument("--point-cloud-file", default="object_clean.ply")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--update-usage-profile", default=None)
    parser.add_argument("--usage-asset-prefix", default="assets/object_models")
    parser.add_argument("--skip-usage-check", action="store_true")
    parser.add_argument("--foundationpose-root", default=None)
    parser.add_argument("--foundationpose-config", default=None)
    parser.add_argument(
        "--reference-session",
        default=None,
        help="Reviewed modeling session.json used to install YOLOE visual-prompt keyframes.",
    )
    parser.add_argument("--role", action="append")
    parser.add_argument("--skill", action="append")
    parser.add_argument("--metadata", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--allow-quality-warning", action="store_true")
    parser.set_defaults(func=run_install)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offline_object_modeling",
        description="Build canonical object meshes with Object Capture or vessel templates.",
    )
    subparsers = parser.add_subparsers(dest="command")

    assisted_spec = subparsers.add_parser(
        "create-assisted-spec",
        help="Create a starter JSON specification for reviewed transparent photos.",
    )
    assisted_spec.add_argument("--template", required=True)
    assisted_spec.add_argument("--mat-manifest", required=True)
    assisted_spec.add_argument("--object-name", default=None)
    assisted_spec.add_argument("--output", required=True)
    assisted_spec.add_argument("--overwrite", action="store_true")
    assisted_spec.set_defaults(func=run_create_assisted_spec)

    assisted_prepare = subparsers.add_parser(
        "prepare-assisted-parametric",
        help="Calibrate one to three photos for manual contour drawing.",
    )
    assisted_prepare.add_argument("--spec", required=True)
    assisted_prepare.add_argument("--session-dir", required=True)
    assisted_prepare.add_argument("--overwrite", action="store_true")
    assisted_prepare.set_defaults(func=run_prepare_assisted_parametric)

    assisted_review = subparsers.add_parser(
        "review-assisted-parametric",
        help="Open the manual contour dialog for a prepared session.",
    )
    assisted_review.add_argument("--session-dir", required=True)
    assisted_review.add_argument("--host", default="127.0.0.1")
    assisted_review.add_argument("--port", type=int, default=8765)
    assisted_review.add_argument("--no-open", action="store_true")
    assisted_review.add_argument("--keep-serving", action="store_true")
    assisted_review.add_argument(
        "--output-dir",
        default=None,
        help="Generate the mesh here after all uploaded views are confirmed.",
    )
    assisted_review.add_argument("--overwrite", action="store_true")
    assisted_review.add_argument("--registration-points", type=int, default=20000)
    assisted_review.set_defaults(func=run_review_assisted_parametric)

    assisted_build = subparsers.add_parser(
        "build-assisted-parametric",
        help="Measure approved contours and generate the parametric model.",
    )
    assisted_build.add_argument("--session-dir", required=True)
    assisted_build.add_argument("--output-dir", required=True)
    assisted_build.add_argument("--overwrite", action="store_true")
    assisted_build.add_argument("--registration-points", type=int, default=20000)
    assisted_build.set_defaults(func=run_build_assisted_parametric)

    assisted_camera = subparsers.add_parser(
        "calibrate-assisted-camera",
        help="Estimate handheld-phone intrinsics and per-photo poses from EXIF and mat tags.",
    )
    assisted_camera.add_argument(
        "--session-dir",
        action="append",
        required=True,
        help="Prepared assisted session; repeat for all photographs from the camera.",
    )
    assisted_camera.add_argument("--output", required=True)
    assisted_camera.add_argument("--default-focal-length-35mm", type=float, default=None)
    assisted_camera.add_argument("--no-update-sessions", action="store_true")
    assisted_camera.set_defaults(func=run_calibrate_assisted_camera)

    catalog = subparsers.add_parser(
        "list-parametric-templates", help="Print vessel template schemas."
    )
    catalog.add_argument("--template", default=None)
    catalog.add_argument("--output", default=None)
    catalog.set_defaults(func=run_list_parametric_templates)

    capture = subparsers.add_parser(
        "reconstruct-object-capture",
        help="Reconstruct a metric textured mesh with Apple Object Capture.",
    )
    capture.add_argument("--video", action="append", default=[])
    capture.add_argument("--photos-dir", action="append", default=[])
    capture.add_argument("--output-dir", required=True)
    capture.add_argument("--object-name", default="object")
    capture.add_argument("--overwrite", action="store_true")
    capture.add_argument("--mat-manifest", required=True)
    capture.add_argument(
        "--detail",
        choices=["preview", "reduced", "medium", "full", "raw"],
        default="full",
    )
    capture.add_argument("--object-capture-bin", default=None)
    capture.add_argument("--prepare-only", action="store_true")
    _add_media_filter_arguments(
        capture,
        target_fps=5.0,
        max_frames=80,
        min_frames=40,
        min_sharpness=45.0,
        image_quality=95,
    )
    capture.add_argument("--min-total-images", type=int, default=30)
    capture.add_argument("--mat-crop-margin-mm", type=float, default=5.0)
    capture.add_argument("--mat-plane-exclusion-mm", type=float, default=8.0)
    capture.add_argument("--mat-z-abs-max-mm", type=float, default=250.0)
    capture.add_argument("--max-face-area-mm2", type=float, default=100.0)
    capture.add_argument("--mat-min-tagged-frames", type=int, default=12)
    capture.add_argument("--mat-min-tags-per-frame", type=int, default=2)
    capture.add_argument("--mat-max-reprojection-error-px", type=float, default=4.0)
    capture.add_argument(
        "--sample-ordering",
        choices=["auto", "sequential", "unordered"],
        default="auto",
    )
    capture.add_argument(
        "--feature-sensitivity", choices=["normal", "high"], default="high"
    )
    capture.add_argument("--object-masking", choices=["auto", "off"], default="auto")
    capture.add_argument(
        "--no-pose-aware-keyframes",
        dest="pose_aware_keyframes",
        action="store_false",
    )
    capture.set_defaults(pose_aware_keyframes=True)
    capture.add_argument("--keyframe-max-reprojection-error-px", type=float, default=4.0)
    capture.add_argument("--registration-points", type=int, default=20000)
    capture.set_defaults(func=run_reconstruct_object_capture)

    check = subparsers.add_parser("check", help="Check local dependencies.")
    check.add_argument(
        "--backend", choices=["object-capture", "parametric"], default="object-capture"
    )
    check.set_defaults(func=run_check)
    _add_install_parser(subparsers)
    return parser


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except Exception as exc:
        print("ERROR: %s" % exc)
        return 1
