# Camera calibration boards

Generated printable boards:

- `checkerboard_opencv_9x6_25mm_A4_landscape.pdf`
- `aprilgrid_tag36h11_6x4_30mm_A4_landscape.pdf`

Print settings:

- Paper: A4 landscape
- Scale: 100%
- Disable "fit to page" / "shrink to printable area"
- Print on matte paper if possible, then mount it flat on a rigid board.

Use the checkerboard first for ordinary OpenCV camera intrinsic calibration:

- Inner corners: 9 x 6
- Square size: 25 mm
- Config: `opencv_checkerboard_9x6_25mm.yaml`

Use the AprilGrid when your calibration tool supports AprilTag grids, such as Kalibr:

- Family: tag36h11
- Tags: 6 x 4
- Tag IDs: 0-23, row-major
- Tag black-edge size: 30 mm
- Gap between neighboring black tag edges: 9 mm
- Normalized tag spacing: 0.3
- Config: `kalibr_aprilgrid_tag36h11_6x4_30mm.yaml`

After printing:

- Measure the 100 mm check line on the page.
- Measure one checkerboard square or one AprilTag black edge.
- If the physical size differs, use the measured size in the calibration config.

Practical note:

- Keep the board flat and avoid glossy reflections.
- Capture images from different positions, distances, and tilts.
- Do not leave the AprilGrid visible while running tabletop localization, because it includes ID 0.
