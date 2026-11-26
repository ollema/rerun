# Kannala-Brandt validation harness

Synthetic ground truth for Rerun's Kannala-Brandt (OpenCV fisheye) camera support.

Everything here is deterministic and runs headless.
The scripts are modules of the `tests.python.kannala_brandt` package, so run them from the repository root with `-m`.

## Files

| File | Purpose |
|---|---|
| `kb_reference.py` | Float64 NumPy implementation of the model: projection, unprojection, fold angle, valid and view limits, ray warp and line clipping |
| `calibrations.py` | The test calibrations `front_wide`, `rear_side` and `surround` |
| `export_vectors.py` | Writes `kb_reference_vectors.json`, the reference vectors for the Rust tests |
| `kb_reference_vectors.json` | Committed output of `export_vectors.py`; a test checks it is up to date |
| `scene.py` | Camera poses and the three synthetic scenes: boxes, lane lines and markers at chosen angles θ |
| `render.py` | Ray-casts the scenes through the reference model, and writes images, overlays and reference polylines to `out/` |
| `make_video.py` | Encodes 30 frames (2 s at 15 fps) with a moving camera as H.264 High profile without B-frames, and checks the result with `ffprobe` |
| `log_scene.py` | Logs a scene to Rerun: the camera, its image or video, the 3D content, and the 2D oracle (the reference projection, in dark grey) |
| `e2e_check.py` | End-to-end check in a headless Viewer: screenshots the camera view and compares the drawn overlay with the reference, live and after an `.rrd` reload |
| `test_kb_reference.py` | Tests of everything above |

## The model

For a camera-space point `(x, y, z)` (RDF), `r = √(x² + y²)` and `θ = atan2(r, z)`.
The distorted angle is `θ_d = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)`, and the pixel is `(fx · θ_d · x / r + cx, fy · θ_d · y / r + cy)`.

- **Fold angle:** the first θ at which `θ_d` stops increasing.
  Beyond it, the model can't be inverted, and OpenCV projects points to wrong, sometimes mirrored, pixels.
- **θ_valid** is `min(fold angle, π − 1e-3)`.
  Projection and unprojection return NaN beyond it.
- **θ_view** is the drawing limit: the smaller of θ_valid and the angle that reaches the corners of the image enlarged by 50 % on each side.

OpenCV is used as the reference only where it is valid: θ < 90°, θ below the fold and, for unprojection, `θ_d < π/2`.

## Scenes

The world is FLU (z up, ground at z = 0), and cameras are RDF.

- **`front_wide`:** a forward camera, with boxes at both image edges and a straight line across the whole field of view.
- **`rear_side`:** a rear-left camera whose `θ_d` folds at 50.8°.
  The `fold_line` runs from θ = 30° to 80°, and markers beyond the fold must not appear.
- **`surround`:** a camera that sees beyond 180°, with the `behind_plane` box straddling its z = 0 plane and markers up to θ = 110°.

In the overlays, the reference polylines and marker crosses are drawn over the ray-cast image.
They should line up exactly, and nothing should be mirrored.

## Commands

```sh
# Run the tests (the repository .venv has numpy, opencv and pytest):
pixi run uvpy -m pytest tests/python/kannala_brandt

# Regenerate the reference vectors after changing the model or the calibrations:
pixi run uvpy -m tests.python.kannala_brandt.export_vectors

# Render the scenes, overlays and reference polylines into out/ (git-ignored):
pixi run uvpy -m tests.python.kannala_brandt.render --calib all

# Make a video (needs ffmpeg and ffprobe on PATH, or --ffmpeg/--ffprobe):
pixi run uvpy -m tests.python.kannala_brandt.make_video --calib front_wide --out /tmp/kb_front.mp4

# Log a still image to an .rrd, with a plain pinhole camera (the "before" state):
pixi run uvpy -m tests.python.kannala_brandt.log_scene --calib rear_side --pinhole-only --out /tmp/kb_rear_before.rrd

# Log a video to a viewer; without a path, --video uses (and if needed makes) out/<calib>.mp4:
pixi run uvpy -m tests.python.kannala_brandt.log_scene --calib front_wide --video

# Check the overlay end to end in a headless Viewer (needs `pixi run rerun-build` first; writes out/e2e/):
pixi run uvpy -m tests.python.kannala_brandt.e2e_check
```

`log_scene.py` logs the Kannala-Brandt coefficients unless `--pinhole-only` is given.
If the Rerun SDK doesn't support them yet, it warns and logs a plain pinhole.
