# AprilTag print plan

Generated page:

- `apriltag_tag36h11_60mm_A4.pdf`
- `apriltag_tag36h11_60mm_A4.png`

Print settings:

- Paper: A4
- Scale: 100%
- Disable "fit to page" / "shrink to printable area"
- After printing, measure the black outer square edge. It should be 60 mm.

Recommended use:

- ID 0: primary tabletop localization tag.
- ID 1-3: spare tags for camera/extrinsic checks, occlusion testing, or future redundant tabletop localization.

Configuration note:

- If the printed black outer square is 60 mm, set AprilTag size to `0.06`.
- If the measured edge differs, use the measured value in meters.
- The current project examples use ID `0` and `size_m: 0.08`; change `size_m` to `0.06` if using this print page.

Placement:

- Start with only ID 0 on the table.
- Put it flat on the tabletop, outside the robot's normal grasp/contact area.
- Keep it visible to the D435 color camera during startup and calibration.
- Align the tag edges with the table axes if you want `tag_to_table` to stay simple.
- Add ID 1-3 only when you need multi-point checks or backup visibility.
