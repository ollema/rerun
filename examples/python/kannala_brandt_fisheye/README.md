<!--[metadata]
title = "Kannala-Brandt fisheye camera"
tags = ["2D", "3D", "Camera", "Pinhole camera", "OpenCV"]
description = "Project a 3D scene into a wide-angle fisheye camera with Kannala-Brandt lens distortion."
channel = "main"
-->

A fisheye camera with Kannala-Brandt lens distortion drives down a street.
The Viewer bends the 3D scene through the same lens model, so lines, boxes and points line up with the distorted camera images.

## Used Rerun types

[`Pinhole`](https://www.rerun.io/docs/reference/types/archetypes/pinhole), [`Image`](https://www.rerun.io/docs/reference/types/archetypes/image),
[`Transform3D`](https://www.rerun.io/docs/reference/types/archetypes/transform3d), [`Boxes3D`](https://www.rerun.io/docs/reference/types/archetypes/boxes3d),
[`LineStrips3D`](https://www.rerun.io/docs/reference/types/archetypes/line_strips3d), [`Points3D`](https://www.rerun.io/docs/reference/types/archetypes/points3d)

## Background

Wide-angle and fisheye lenses don't follow the pinhole model: straight lines in the world appear curved in the image, and the field of view can be more than 180°.
The Kannala-Brandt model, also called the OpenCV fisheye model, describes such lenses with four coefficients `[k1, k2, k3, k4]`.
These are the coefficients `D` that [`cv2.fisheye.calibrate`](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html) returns.

This example renders the camera images itself, by ray-casting a simple street through the lens model.
In a real application, they would come from the camera.

## Logging and visualizing with Rerun

The street is logged once, as static 3D data.
Straight lines are logged with only their two end points: the Viewer subdivides and bends them in the fisheye view.

```python
rr.log(
    "world/lane_lines",
    rr.LineStrips3D(lane_line_segments(), colors=(255, 255, 255), radii=rr.Radius.ui_points(1.5)),
    static=True,
)
```

The camera intrinsics are logged as a [`Pinhole`](https://www.rerun.io/docs/reference/types/archetypes/pinhole) with `kannala_brandt` coefficients.
The focal lengths and the principal point are the camera matrix `K`, exactly as calibrated with OpenCV.

```python
rr.log(
    "world/camera",
    rr.Pinhole(
        focal_length=[FX, FY],
        principal_point=[CX, CY],
        width=WIDTH,
        height=HEIGHT,
        camera_xyz=rr.ViewCoordinates.RDF,
        kannala_brandt=[0.03, -0.006, 0.0012, -0.0002],
    ),
    static=True,
)
```

Each frame logs the pose of the camera and its image.

```python
rr.set_time("time", duration=time_s)
rr.log("world/camera", rr.Transform3D(translation=position, mat3x3=rotation))
rr.log("world/camera", rr.Image(image).compress(jpeg_quality=90))
```

The 2D view of the camera includes the whole 3D scene, so the scene is projected into the image through the lens model:

```python
rrb.Spatial2DView(name="Fisheye camera", origin="/world/camera", contents=["/world/**"])
```

Views of a Kannala-Brandt camera show lines, box wireframes, points and labels.
Meshes and solid fills are not shown.
See [Fisheye cameras](https://rerun.io/docs/logging-and-ingestion/data-model/transforms#fisheye-cameras-kannala-brandt) for the details and limitations.

## Run the code

To run this example, make sure you have the Rerun repository checked out and the latest SDK installed:
```bash
pip install --upgrade rerun-sdk  # install the latest Rerun SDK
git clone git@github.com:rerun-io/rerun.git  # Clone the repository
cd rerun
git checkout latest  # Check out the commit matching the latest SDK release
```

Install the necessary libraries specified in the requirements file:
```bash
pip install -e examples/python/kannala_brandt_fisheye
```

To run this example use
```bash
python -m kannala_brandt_fisheye
```

To see how far off an ideal pinhole projection would be, log the camera without its lens model:
```bash
python -m kannala_brandt_fisheye --pinhole-only
```

You can see all available options with:
```bash
python -m kannala_brandt_fisheye --help
```
