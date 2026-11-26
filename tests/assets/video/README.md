# Test videos

## `kb_front_wide_h264.mp4`

A synthetic fisheye video of the `front_wide` Kannala-Brandt test scene, with the camera moving forward at 8 m/s.
It is 1924×304, 15 fps, 30 frames, H.264 High profile, yuv420p, without B-frames.
The `re_view_spatial` integration test `kannala_brandt_3d_in_2d.rs` checks that 3D overlays line up on it.

Regenerate it from the repository root with:

```sh
pixi run uvpy -m tests.python.kannala_brandt.make_video --calib front_wide --out tests/assets/video/kb_front_wide_h264.mp4
```

The scene and calibration are defined in `tests/python/kannala_brandt/`.
