import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.offline_object_modeling.reference_frames import build_reference_frames


class ReferenceFramesTest(unittest.TestCase):
    def test_builds_cropped_reference_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jpg"
            image = np.zeros((100, 200, 3), dtype=np.uint8)
            image[30:70, 60:160] = 255
            cv2.imwrite(str(source), image)
            session = root / "session.json"
            session.write_text(
                json.dumps(
                    {
                        "views": [
                            {
                                "id": "profile",
                                "approved": True,
                                "source_image": str(source),
                                "annotations": [
                                    {
                                        "role": "object_outer",
                                        "points_px": [[60, 30], [160, 30], [160, 70], [60, 70]],
                                    }
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            output = root / "reference_frames"
            result = build_reference_frames(
                session_path=session,
                output_dir=output,
                object_name="test_object",
                overwrite=False,
            )
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(result["reference_count"], 1)
            self.assertEqual(manifest["object_name"], "test_object")
            self.assertTrue((output / "profile.jpg").is_file())
            self.assertEqual(len(manifest["references"][0]["visual_prompt_bbox_xyxy"]), 4)


if __name__ == "__main__":
    unittest.main()
