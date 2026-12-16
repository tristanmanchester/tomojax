"""Run the tutorial as one Python session on the CPU."""

import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image


def test_center_tutorial(tmp_path):
    guide = Path(__file__).parents[1] / "docs/tutorial.md"
    blocks = re.findall(r"^```python\n(.*?)^```$", guide.read_text(), re.M | re.S)
    assert blocks
    checks = """
assert reference.method == "fourier"
assert abs(fit.scan.detector.center[0]) < 0.1
np.testing.assert_allclose(errors, [0.11, 0.61, 0.11], atol=0.02)
"""
    subprocess.run(
        [sys.executable, "-c", "\n".join(blocks) + checks],
        cwd=tmp_path,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        check=True,
    )
    for name, width in (("projection", 288), ("slices", 1152)):
        with Image.open(tmp_path / f"{name}.png") as image:
            assert image.size == (width, 288)
            pixels = np.asarray(image)
            assert pixels.min() < 5 and pixels.max() > 250
