from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import rerun as rr
from rerun.components import (
    KannalaBrandtCoefficientsBatch,
    PinholeProjectionBatch,
    ResolutionBatch,
    ViewCoordinatesBatch,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from rerun.encodings import Mat3x3Like, Vec2DLike, Vec4DLike, ViewCoordinatesLike

# The rear_side test calibration of `tests/python/kannala_brandt/`.
KANNALA_BRANDT = [-0.02, -0.3, 0.8, -0.8]


def test_pinhole() -> None:
    image_from_cameras: list[Mat3x3Like] = [
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
        np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
    ]
    resolutions: list[Vec2DLike] = [[1, 2], (1, 2), np.array([1, 2])]
    camera_xyzs: list[ViewCoordinatesLike | None] = [
        None,
        rr.archetypes.ViewCoordinates.RDF,
        rr.components.ViewCoordinates.RDF,
        [3, 2, 5],
    ]

    all_arrays = itertools.zip_longest(image_from_cameras, resolutions, camera_xyzs)

    for image_from_camera, resolution, camera_xyz in all_arrays:
        image_from_camera = image_from_camera if image_from_camera is not None else image_from_cameras[-1]

        print(
            f"rr.Pinhole(\n"
            f"    image_from_camera={image_from_camera!s}\n"
            f"    resolution={resolution!s}\n"
            f"    camera_xyz={camera_xyz!s}\n"
            f")",
        )
        arch = rr.Pinhole(image_from_camera=image_from_camera, resolution=resolution, camera_xyz=camera_xyz)
        print(f"{arch}\n")

        assert arch.image_from_camera == PinholeProjectionBatch._converter([1, 2, 3, 4, 5, 6, 7, 8, 9])
        assert arch.resolution == ResolutionBatch._converter([1, 2] if resolution is not None else None)
        assert arch.camera_xyz == ViewCoordinatesBatch._converter(
            rr.components.ViewCoordinates.RDF if camera_xyz is not None else None,
        )


@pytest.fixture
def strict() -> Iterator[None]:
    was_strict = rr.strict_mode()
    rr.set_strict_mode(True)
    yield
    rr.set_strict_mode(was_strict)


@pytest.mark.usefixtures("strict")
@pytest.mark.parametrize(
    "kannala_brandt",
    [KANNALA_BRANDT, tuple(KANNALA_BRANDT), np.array(KANNALA_BRANDT), np.array(KANNALA_BRANDT, dtype=np.float32)],
)
def test_pinhole_kannala_brandt(kannala_brandt: Vec4DLike) -> None:
    arch = rr.Pinhole(focal_length=800, width=962, height=288, kannala_brandt=kannala_brandt)
    assert arch.kannala_brandt == KannalaBrandtCoefficientsBatch._converter(KANNALA_BRANDT)


@pytest.mark.usefixtures("strict")
def test_pinhole_without_kannala_brandt() -> None:
    assert rr.Pinhole(focal_length=800, width=962, height=288).kannala_brandt is None


@pytest.mark.usefixtures("strict")
@pytest.mark.parametrize(
    "kannala_brandt",
    [
        KANNALA_BRANDT[:3],
        [*KANNALA_BRANDT, 0.0, 0.0],
        [[*KANNALA_BRANDT]],
        [-0.02, float("nan"), 0.8, -0.8],
        [-0.02, float("inf"), 0.8, -0.8],
        [-0.02, 1e39, 0.8, -0.8],  # Finite as float64, but not as float32.
        [-0.02, None, 0.8, -0.8],
        ["a", "b", "c", "d"],
    ],
)
def test_pinhole_invalid_kannala_brandt(kannala_brandt: Any) -> None:
    with pytest.raises(ValueError, match="kannala_brandt"):
        rr.Pinhole(focal_length=800, width=962, height=288, kannala_brandt=kannala_brandt)


def test_pinhole_invalid_kannala_brandt_without_strict_mode() -> None:
    was_strict = rr.strict_mode()
    rr.set_strict_mode(False)
    try:
        with pytest.warns(rr.error_utils.RerunWarning, match="kannala_brandt"):
            arch = rr.Pinhole(focal_length=800, width=962, height=288, kannala_brandt=KANNALA_BRANDT[:3])
    finally:
        rr.set_strict_mode(was_strict)

    # The camera is still logged, but without a lens model.
    assert arch.image_from_camera is not None
    assert arch.kannala_brandt is None


@pytest.mark.usefixtures("strict")
def test_pinhole_kannala_brandt_from_fields() -> None:
    arch = rr.Pinhole.from_fields(kannala_brandt=KANNALA_BRANDT)
    assert arch.kannala_brandt == KannalaBrandtCoefficientsBatch._converter(KANNALA_BRANDT)
    assert arch.image_from_camera is None


def test_pinhole_kannala_brandt_rrd_round_trip(tmp_path: Path) -> None:
    with rr.RecordingStream("rerun_example_pinhole_kannala_brandt", recording_id="kb") as recording:
        recording.save(tmp_path / "kb.rrd")
        recording.log(
            "camera", rr.Pinhole(focal_length=800, width=962, height=288, kannala_brandt=KANNALA_BRANDT), static=True
        )
    with rr.RecordingStream("rerun_example_pinhole_kannala_brandt", recording_id="pinhole") as recording:
        recording.save(tmp_path / "pinhole.rrd")
        recording.log("camera", rr.Pinhole(focal_length=800, width=962, height=288), static=True)

    with rr.server.Server(host="127.0.0.1", datasets={"cameras": tmp_path}) as server:
        dataset = server.client().get_dataset("cameras")
        kb_table = dataset.filter_segments("kb").reader(index=None).to_arrow_table()
        pinhole_table = dataset.filter_segments("pinhole").reader(index=None).to_arrow_table()

    column = "/camera:Pinhole:kannala_brandt"
    # One row, holding a batch of one component.
    assert kb_table.column(column).to_pylist() == [[[np.float32(k).item() for k in KANNALA_BRANDT]]]
    # The dataset schema is shared by both recordings, so the column exists but is null.
    assert pinhole_table.column(column).to_pylist() == [None]
    assert pinhole_table.column("/camera:Pinhole:image_from_camera").to_pylist() != [None]
