import tempfile
import unittest
from pathlib import Path

import numpy as np
import zarr

from rectolift import lift, project, write_zarr


def plane():
    y, x = np.mgrid[:3, :4] * 4
    return np.stack((y * 0 + 32, y + 8, x + 8), -1).astype(np.float32)


class TestLift(unittest.TestCase):
    def test_pixel_centre(self):
        p, n, ok = project(plane(), np.array([[1, 2]]), 4)
        self.assertTrue(ok[0])
        # In ZYX component order, e_col cross e_row points toward decreasing z.
        np.testing.assert_allclose(n, [[-1, 0, 0]])
        np.testing.assert_allclose(p, [[31.5, 9.5, 10.5]])

    def test_invalid_quad(self):
        a = plane()
        a[1, 1] = -1
        self.assertFalse(project(a, np.array([[1, 2]]), 4)[2][0])

    def test_degenerate(self):
        self.assertFalse(project(np.ones_like(plane()), np.array([[1, 2]]), 4)[2][0])

    def test_phase_search(self):
        from scipy.ndimage import map_coordinates

        from calibrate import probe

        yy, xx = np.mgrid[:20, :20] * 4
        g = np.stack([yy * 0 + 16, yy + 4, xx + 4], -1).astype("f")
        ct = np.random.default_rng(5).integers(0, 256, size=(32, 88, 88), dtype="u1")
        y, x = np.mgrid[:64, :64]
        r = map_coordinates(ct, [y * 0 + 15.5, y + 4.5, x + 4.5], order=1)
        scores = probe(g, 4, ct, r[None], 0, 0, 0)
        self.assertEqual(scores[0][1], (0.5, 0.5, 0.5))
        self.assertLess(scores[0][0], 1.0)

    def test_mask(self):
        fg = np.ones((12, 16), "u1")
        mask = np.zeros_like(fg)
        mask[1, 2] = 1
        pts = lift(plane(), fg, mask, (64, 64, 64), 4, (0.5, 0.5, 0.5))
        self.assertEqual(pts["label"].tolist(), [1])

    def test_mismatched_canvas(self):
        a = np.ones((10, 16), "u1")
        with self.assertRaises(ValueError):
            lift(plane(), a, a, (64, 64, 64), 4, (0, 0, 0))

    def test_chunk_boundary_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "src.npz"
            dst = Path(td) / "labels.zarr"
            np.savez(
                f,
                zyx=np.array([[127, 3, 4], [128, 3, 4], [129, 1, 2]]),
                normal_zyx=np.array([[1, 0, 0]] * 3),
                label=np.array([0, 1, 1], np.uint8),
            )
            info = write_zarr([f], (130, 6, 7), dst, "test", 1)
            v = zarr.open_group(str(dst), mode="r")["0"]
            self.assertEqual(info["removed_conflicts"], 2)
            self.assertEqual(v[125:, 3, 4].tolist(), [0, 1, 0, 0, 2])
            self.assertEqual(v[128:, 1, 2].tolist(), [2, 2])
            with self.assertRaises(FileExistsError):
                write_zarr([f], (130, 6, 7), dst, "test", 1)


if __name__ == "__main__":
    unittest.main()
