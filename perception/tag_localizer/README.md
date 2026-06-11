# Tag Localizer

This module turns AprilTag detections into a live tabletop coordinate frame.
It is meant to run beside FoundationPose:

```text
D435 RGB + camera_info -> apriltag_ros -> camera -> tag
TF robot_base -> camera
tag_localizer -> robot_base -> table_frame
FoundationPose -> object poses
```

The core calculation is:

```text
T_reference_table = T_reference_camera * T_camera_tag * T_tag_table
```

`apriltag_ros` is still the tag detector. This module only consumes its output
and publishes the table frame used by manipulation.

## Configure

Copy `config/table_tag.example.json` and edit:

- `reference_frame`: usually `robot_base`, or `map` if you want a map-level table frame.
- `camera_frame`: the optical frame used by the tag detector.
- `tag_detection_topic`: the detection topic from `apriltag_ros`.
- `id`: the physical tag id placed on the table.
- `size_m`: recorded for deployment notes; `apriltag_ros` also needs this value in its own config.
- `tag_to_table`: fixed measured pose from tag frame to `table_frame`.

If the table origin is the center of the tag and the tag axes match the table
axes, keep `tag_to_table` as identity. If the table origin is a corner or center
of the tabletop, measure that offset once and put it in `xyz`.

## Run In ROS2

Build and run `apriltag_ros` in the ROS2 workspace first, with the D435 color
image and camera info topics. Then run:

```bash
PYTHONPATH=/path/to/Robot/perception python3 -m tag_localizer.ros2_table_localizer_node \
  --ros-args -p config_path:=/path/to/Robot/perception/tag_localizer/config/table_tag.example.json
```

Expected outputs:

- `/table_pose`: `geometry_msgs/PoseStamped`
- `/tf`: `reference_frame -> table_frame`, when `publish_tf` is true

FoundationPose does not need to recognize the tag. It can continue to estimate
object poses after this node has updated the table frame.
