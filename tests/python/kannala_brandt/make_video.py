"""
Render a short H.264 video of a synthetic fisheye scene with a moving camera.

The camera moves with the scene's velocity; frame `i` is rendered at `scene.pose_at(i / FPS)`.

Run from the repository root:

```sh
pixi run uvpy -m tests.python.kannala_brandt.make_video --calib front_wide --out /tmp/kb_front.mp4
```
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .calibrations import CALIBRATIONS
from .render import render
from .scene import make_scene

FPS = 15
NUM_FRAMES = 30


@dataclass(frozen=True)
class VideoInfo:
    codec_name: str
    profile: str
    width: int
    height: int
    has_b_frames: int
    num_frames: int


def find_tool(name: str, explicit: str | None = None) -> str:
    path = explicit or shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"Couldn't find {name}; install it or pass its path explicitly")
    return path


def frame_time(index: int, fps: int = FPS) -> float:
    return index / fps


def make_video(
    calib: str, out: Path, *, num_frames: int = NUM_FRAMES, fps: int = FPS, ffmpeg: str | None = None
) -> None:
    """Encode `num_frames` rendered frames as H.264 (High profile, no B-frames, yuv420p) in an MP4."""
    scene = make_scene(calib)
    width, height = scene.calibration.width, scene.calibration.height
    command = [
        find_tool("ffmpeg", ffmpeg),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-bf",
        "0",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        try:
            for index in range(num_frames):
                process.stdin.write(render(scene, scene.pose_at(frame_time(index, fps))).rgb.tobytes())
        finally:
            process.stdin.close()
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {process.returncode}\nFile path: {out}")


def probe_video(path: Path, *, ffprobe: str | None = None) -> VideoInfo:
    command = [
        find_tool("ffprobe", ffprobe),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=codec_name,profile,width,height,has_b_frames,nb_read_frames",  # NOLINT: ffprobe field name
        "-of",
        "json",
        str(path),
    ]
    stream = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)["streams"][0]
    return VideoInfo(
        codec_name=stream["codec_name"],
        profile=stream["profile"],
        width=int(stream["width"]),
        height=int(stream["height"]),
        has_b_frames=int(stream["has_b_frames"]),
        num_frames=int(stream["nb_read_frames"]),  # NOLINT: ffprobe field name
    )


def check_video(path: Path, calib: str, *, num_frames: int = NUM_FRAMES, ffprobe: str | None = None) -> VideoInfo:
    """Check that the video is H.264 High profile without B-frames, with the calibration's resolution."""
    info = probe_video(path, ffprobe=ffprobe)
    calibration = CALIBRATIONS[calib]
    expected = VideoInfo("h264", "High", calibration.width, calibration.height, 0, num_frames)
    if info != expected:
        raise ValueError(f"Unexpected video stream: got {info}, expected {expected}\nFile path: {path}")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", choices=list(CALIBRATIONS), required=True, help="Calibration and scene to render")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path")
    parser.add_argument("--frames", type=int, default=NUM_FRAMES, help="Number of frames")
    parser.add_argument("--ffmpeg", help="Path to ffmpeg (default: from PATH)")
    parser.add_argument("--ffprobe", help="Path to ffprobe (default: from PATH)")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    make_video(args.calib, args.out, num_frames=args.frames, ffmpeg=args.ffmpeg)
    info = check_video(args.out, args.calib, num_frames=args.frames, ffprobe=args.ffprobe)
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB, {info})")


if __name__ == "__main__":
    main()
