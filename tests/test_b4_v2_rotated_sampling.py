import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')


PROJECT_ROOT = Path(__file__).parents[1]


def test_obb_sampling_rotates_region_offsets():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import (
        ClassScalePrototypeAligner)

    aligner = ClassScalePrototypeAligner(
        in_channels=4, class_pairs=((0, 6),), rotate_sampling=True)
    points = aligner._sampling_points(
        centers=torch.tensor([[16., 16.]]),
        widths=torch.tensor([8.]),
        heights=torch.tensor([4.]),
        scale=0,
        image_w=32,
        image_h=32,
        angles=torch.tensor([math.pi / 2]))

    expected_xy = torch.tensor([17., 14.])
    expected = expected_xy * 2 / 31 - 1
    assert torch.allclose(points[0, 0], expected, atol=1e-6)
