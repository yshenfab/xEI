from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from open.teaching.paths import default_teaching_mat_manifest
from open.teaching.teach_pose_capture import (
    capture_foundationpose_object_pose,
    capture_mat_object_pose,
    identity_pose,
    load_json_file,
    load_pose,
    update_annotation_file,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture teach-time object pose and write a drag-teach annotation.",
    )
    subparsers = parser.add_subparsers(dest="source", required=True)

    mat = subparsers.add_parser(
        "mat",
        parents=[_common_parser()],
        help="Use teaching_mat_a4_light AprilTags for a movable object.",
    )
    mat.add_argument("--image", required=True, help="RGB/gray image where the teaching mat AprilTags are visible.")
    mat.add_argument(
        "--mat-manifest",
        default=str(default_teaching_mat_manifest()),
        help="teaching_mat_*_manifest.json generated with open.tools.generate_teach_mat. Defaults to agent/assets/teaching/teaching_mat_a4_light_manifest.json.",
    )
    mat.add_argument("--camera-info", required=True, help="JSON/YAML camera intrinsics with fx/fy/cx/cy and optional distortion.")
    mat.add_argument("--camera-pose", required=True, help="Pose JSON/object file for T_base_camera.")
    mat.add_argument(
        "--mat-object-pose",
        help="Pose JSON/object file for T_mat_object. Defaults to identity when object is centered/aligned on the mat.",
    )
    mat.set_defaults(func=_run_mat)

    fp = subparsers.add_parser(
        "foundationpose",
        parents=[_common_parser()],
        help="Use FoundationPose for an immovable object.",
    )
    fp.add_argument("--service-url", help="FoundationPose service URL, e.g. http://gpu-pc:8088.")
    fp.add_argument("--response-json", help="Saved FoundationPose response JSON/YAML. Used instead of --service-url.")
    fp.add_argument("--target-query", action="append", help="Optional target query sent to FoundationPose. Defaults to --object.")
    fp.add_argument("--timeout-s", type=float, default=3.0, help="HTTP timeout in seconds.")
    fp.add_argument("--rgb-npy", help="Optional RGB .npy file for service /estimate.")
    fp.add_argument("--depth-npy", help="Optional depth .npy file for service /estimate.")
    fp.add_argument("--camera-info", help="Camera info JSON/YAML required when --rgb-npy/--depth-npy are used.")
    fp.add_argument("--camera-pose", help="Pose JSON/object file for T_base_camera if service returns camera-frame pose.")
    fp.add_argument("--scene-id", help="Optional scene id forwarded to FoundationPose service.")
    fp.set_defaults(func=_run_foundationpose)

    manual = subparsers.add_parser(
        "manual",
        parents=[_common_parser()],
        help="Write an already converted object_pose_at_teach into annotation.",
    )
    manual.add_argument("--object-pose", required=True, help="Pose JSON/object file already expressed in --base-frame.")
    manual.add_argument(
        "--pose-source",
        default="manual_fixed_pose",
        choices=["fiducial", "probe", "manual_fixed_pose", "teach_mat_apriltag", "foundationpose"],
        help="Pose source to record in annotation.",
    )
    manual.add_argument("--mobility", choices=["movable", "immovable"], default="immovable")
    manual.set_defaults(func=_run_manual)

    args = parser.parse_args(argv)
    result = args.func(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _common_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--annotation", required=True, help="Annotation YAML/JSON file to create or update.")
    parser.add_argument("--object", required=True, help="Root object name from usage_profile.yaml.")
    parser.add_argument("--skill", help="Canonical skill name to set in annotation.")
    parser.add_argument("--source-csv", help="Drag-teach CSV file name/path to set in annotation.")
    parser.add_argument("--arm", help="Default arm to set in annotation.")
    parser.add_argument("--base-frame", default="robot_base", help="Target frame for object_pose_at_teach.")
    parser.add_argument(
        "--reference-object",
        help="Update object_poses_at_teach/reference object instead of the root object pose.",
    )
    return parser


def _run_mat(args: argparse.Namespace) -> dict[str, Any]:
    object_pose = capture_mat_object_pose(
        image_path=Path(args.image).expanduser(),
        manifest_path=Path(args.mat_manifest).expanduser(),
        camera_info_path=Path(args.camera_info).expanduser(),
        camera_pose=load_pose(args.camera_pose, context="camera_pose"),
        mat_object_pose=load_pose(args.mat_object_pose, default=identity_pose(), context="mat_object_pose"),
        base_frame=args.base_frame,
    )
    annotation = update_annotation_file(
        path=Path(args.annotation).expanduser(),
        object_name=args.object,
        object_mobility="movable",
        object_pose_source="teach_mat_apriltag",
        object_pose_at_teach=object_pose,
        source_csv=args.source_csv,
        skill=args.skill,
        arm=args.arm,
        reference_object=args.reference_object,
    )
    return {"object_pose_at_teach": object_pose, "annotation": str(Path(args.annotation).expanduser()), "updated": annotation}


def _run_foundationpose(args: argparse.Namespace) -> dict[str, Any]:
    response = load_json_file(Path(args.response_json).expanduser()) if args.response_json else None
    object_pose = capture_foundationpose_object_pose(
        object_name=args.reference_object or args.object,
        response=response,
        service_url=args.service_url,
        target_queries=args.target_query,
        output_frame=args.base_frame,
        timeout_s=args.timeout_s,
        rgb_path=Path(args.rgb_npy).expanduser() if args.rgb_npy else None,
        depth_path=Path(args.depth_npy).expanduser() if args.depth_npy else None,
        camera_info_path=Path(args.camera_info).expanduser() if args.camera_info else None,
        scene_id=args.scene_id,
        camera_pose=load_pose(args.camera_pose, context="camera_pose") if args.camera_pose else None,
    )
    annotation = update_annotation_file(
        path=Path(args.annotation).expanduser(),
        object_name=args.object,
        object_mobility="immovable",
        object_pose_source="foundationpose",
        object_pose_at_teach=object_pose,
        source_csv=args.source_csv,
        skill=args.skill,
        arm=args.arm,
        reference_object=args.reference_object,
    )
    return {"object_pose_at_teach": object_pose, "annotation": str(Path(args.annotation).expanduser()), "updated": annotation}


def _run_manual(args: argparse.Namespace) -> dict[str, Any]:
    object_pose = load_pose(args.object_pose, context="object_pose")
    object_pose["frame_id"] = args.base_frame
    annotation = update_annotation_file(
        path=Path(args.annotation).expanduser(),
        object_name=args.object,
        object_mobility=args.mobility,
        object_pose_source=args.pose_source,
        object_pose_at_teach=object_pose,
        source_csv=args.source_csv,
        skill=args.skill,
        arm=args.arm,
        reference_object=args.reference_object,
    )
    return {"object_pose_at_teach": object_pose, "annotation": str(Path(args.annotation).expanduser()), "updated": annotation}


if __name__ == "__main__":
    raise SystemExit(main())
