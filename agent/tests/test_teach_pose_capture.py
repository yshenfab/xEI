import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from open.config import load_config_file
from open.teaching.paths import (
    default_teaching_mat_manifest,
    drag_teach_recorder_dir,
    openarm_ros2_src_dir,
    teaching_assets_dir,
)
from open.teaching.teach_pose_capture import (
    capture_foundationpose_object_pose,
    capture_mat_object_pose,
    detect_mat_pose_in_camera,
    update_annotation_file,
)


class TeachPoseCaptureTest(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("cv2"),
        "OpenCV未安装；标记检测属于现场视觉环境验证",
    )
    def test_mat_pose_ignores_inconsistent_duplicate_tag_id(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "mat.png"
            manifest_path = root / "mat_manifest.json"
            camera_info_path = root / "camera_info.json"
            cv2.imwrite(str(image_path), np.zeros((480, 640), dtype=np.uint8))
            manifest = {
                "width_mm": 200.0,
                "height_mm": 120.0,
                "tags": [
                    {
                        "id": tag_id,
                        "family": "tag36h11",
                        "marker_x_mm": x,
                        "marker_y_mm": y,
                        "marker_size_mm": 20.0,
                    }
                    for tag_id, x, y in (
                        (0, 10.0, 10.0),
                        (1, 170.0, 10.0),
                        (2, 170.0, 90.0),
                        (3, 10.0, 90.0),
                    )
                ],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            camera_info_path.write_text(
                json.dumps({"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}),
                encoding="utf-8",
            )
            camera_matrix = np.array(
                [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
            )
            tag_corners = []
            ids = []
            from open.teaching.teach_pose_capture import _tag_corners_mat_m

            for tag in manifest["tags"]:
                points = np.asarray(
                    _tag_corners_mat_m(tag, width_mm=200.0, height_mm=120.0),
                    dtype=np.float64,
                )
                projected, _ = cv2.projectPoints(
                    points,
                    np.zeros(3),
                    np.array([0.0, 0.0, 1.0]),
                    camera_matrix,
                    np.zeros(5),
                )
                tag_corners.append(projected.reshape(1, 4, 2).astype(np.float32))
                ids.append([tag["id"]])
            tag_corners.insert(
                2,
                np.array([[[520.0, 40.0], [550.0, 40.0], [550.0, 70.0], [520.0, 70.0]]], dtype=np.float32),
            )
            ids.insert(2, [1])

            with mock.patch(
                "open.teaching.teach_pose_capture._detect_markers",
                return_value=(tag_corners, np.asarray(ids, dtype=np.int32), []),
            ):
                pose = detect_mat_pose_in_camera(
                    image_path=image_path,
                    manifest_path=manifest_path,
                    camera_info_path=camera_info_path,
                )

        self.assertAlmostEqual(pose["x"], 0.0, places=5)
        self.assertAlmostEqual(pose["y"], 0.0, places=5)
        self.assertAlmostEqual(pose["z"], 1.0, places=5)
        self.assertEqual(pose["metadata"]["duplicate_tag_ids"], [1])
        self.assertEqual(pose["metadata"]["candidate_combinations"], 2)
        self.assertLess(pose["metadata"]["reprojection_rmse_px"], 1e-4)

    def test_teaching_paths_point_to_agent_assets_and_creo_control(self):
        self.assertTrue(teaching_assets_dir().exists())
        self.assertTrue(default_teaching_mat_manifest().exists())
        self.assertTrue(openarm_ros2_src_dir().exists())
        self.assertTrue(drag_teach_recorder_dir().exists())
        self.assertIn("agent/assets/teaching", str(teaching_assets_dir()))
        self.assertIn("Creo OpenArm Edition/Control/legacy/openarm_drag_teach", str(drag_teach_recorder_dir()))

    def test_update_annotation_file_writes_manual_immovable_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            annotation_path = Path(tmp) / "panel.annotation.json"

            annotation = update_annotation_file(
                path=annotation_path,
                object_name="fixed_button_panel",
                object_mobility="immovable",
                object_pose_source="manual_fixed_pose",
                object_pose_at_teach={
                    "frame_id": "robot_base",
                    "x": 0.4,
                    "y": 0.1,
                    "z": 0.2,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 1.57,
                },
                source_csv="panel_press.csv",
                skill="press_button",
                arm="right",
            )

            loaded = load_config_file(annotation_path)

        self.assertEqual(annotation["object"], "fixed_button_panel")
        self.assertEqual(loaded["object_pose_source"], "manual_fixed_pose")
        self.assertEqual(loaded["object_pose_at_teach"]["frame_id"], "robot_base")
        self.assertEqual(loaded["source_csv"], "panel_press.csv")

    def test_update_annotation_file_rejects_movable_foundationpose(self):
        with tempfile.TemporaryDirectory() as tmp:
            annotation_path = Path(tmp) / "bad.annotation.json"
            with self.assertRaisesRegex(ValueError, "movable objects"):
                update_annotation_file(
                    path=annotation_path,
                    object_name="handled_beaker_250ml",
                    object_mobility="movable",
                    object_pose_source="foundationpose",
                    object_pose_at_teach={
                        "frame_id": "robot_base",
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    },
                )

    def test_capture_foundationpose_object_pose_uses_service_response(self):
        pose = capture_foundationpose_object_pose(
            object_name="fixed_button_panel",
            output_frame="robot_base",
            response={
                "objects": [
                    {
                        "name": "fixed_button_panel",
                        "frame_id": "robot_base",
                        "pose": {
                            "x": 0.2,
                            "y": 0.3,
                            "z": 0.4,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": 0.5,
                        },
                    }
                ]
            },
        )

        self.assertEqual(pose["frame_id"], "robot_base")
        self.assertAlmostEqual(pose["x"], 0.2)
        self.assertAlmostEqual(pose["yaw"], 0.5)

    def test_capture_foundationpose_composes_camera_frame_pose(self):
        pose = capture_foundationpose_object_pose(
            object_name="fixed_button_panel",
            output_frame="robot_base",
            camera_pose={
                "x": 1.0,
                "y": 2.0,
                "z": 3.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
            response={
                "objects": [
                    {
                        "name": "fixed_button_panel",
                        "frame_id": "camera_color_optical_frame",
                        "pose": {
                            "x": 0.1,
                            "y": 0.2,
                            "z": 0.3,
                            "roll": 0.0,
                            "pitch": 0.0,
                            "yaw": 0.0,
                        },
                    }
                ]
            },
        )

        self.assertEqual(pose["frame_id"], "robot_base")
        self.assertAlmostEqual(pose["x"], 1.1)
        self.assertAlmostEqual(pose["y"], 2.2)
        self.assertAlmostEqual(pose["z"], 3.3)

    def test_capture_mat_object_pose_composes_detected_mat_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "mat.png"
            manifest_path = root / "mat_manifest.json"
            camera_info_path = root / "camera_info.json"
            image_path.write_bytes(b"placeholder")
            manifest_path.write_text(json.dumps({"tags": []}), encoding="utf-8")
            camera_info_path.write_text(json.dumps({"fx": 1, "fy": 1, "cx": 0, "cy": 0}), encoding="utf-8")

            from open.teaching import teach_pose_capture

            original = teach_pose_capture.detect_mat_pose_in_camera
            teach_pose_capture.detect_mat_pose_in_camera = lambda **_: {
                "x": 0.1,
                "y": 0.2,
                "z": 0.3,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "frame_id": "camera_color_optical_frame",
            }
            try:
                pose = capture_mat_object_pose(
                    image_path=image_path,
                    manifest_path=manifest_path,
                    camera_info_path=camera_info_path,
                    camera_pose={
                        "x": 1.0,
                        "y": 0.0,
                        "z": 0.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    },
                    mat_object_pose={
                        "x": 0.0,
                        "y": 0.5,
                        "z": 0.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    },
                    base_frame="robot_base",
                )
            finally:
                teach_pose_capture.detect_mat_pose_in_camera = original

        self.assertEqual(pose["frame_id"], "robot_base")
        self.assertAlmostEqual(pose["x"], 1.1)
        self.assertAlmostEqual(pose["y"], 0.7)
        self.assertAlmostEqual(pose["z"], 0.3)


if __name__ == "__main__":
    unittest.main()
