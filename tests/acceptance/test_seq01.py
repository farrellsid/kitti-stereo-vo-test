"""Post-hoc analysis A4: the two label-free measures the seq-01 diagnosis uses.

Interface (svo.diagnose):
- ego_inconsistent_share(X_t, p1, T_gt, K, thresh_px) -> float: share of the given points whose
  reprojection error under the GT relative motion, |project(to_next_frame(T_gt, X_t)) - p1|
  (Euclidean, pixels), EXCEEDS thresh_px.
- bucket_occupancy(pts, w, h, grid=(6, 16)) -> int: number of occupied cells when a w x h image
  is split into grid = (rows, cols) cells, the layout svo.vo's detector uses (bucket_grid is
  (rows, cols); cell edges at linspace(0, w, cols + 1) and linspace(0, h, rows + 1)).
"""
import numpy as np
import pytest

diag = pytest.importorskip("svo.diagnose")
cov = pytest.importorskip("svo.cov")
if not (hasattr(diag, "ego_inconsistent_share") and hasattr(diag, "bucket_occupancy")):
    pytest.skip("svo.diagnose seq01 functions not built yet", allow_module_level=True)

from scipy.spatial.transform import Rotation  # noqa: E402

FX, CX, CY = 718.856, 607.1928, 185.2157
K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])
W = 1241


def test_half_the_points_on_an_independently_moving_object():
    rng = np.random.default_rng(11)
    n = 100
    X = np.column_stack([rng.uniform(-8, 8, n), rng.uniform(-1.5, 1.5, n), rng.uniform(8, 40, n)])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", 0.5, degrees=True).as_matrix()
    T[:3, 3] = (0.0, 0.0, 1.2)
    p1 = cov.project(cov.to_next_frame(T, X), K)      # static scene: exact under GT motion
    car = np.arange(n) % 2 == 1                       # every other point rides on a car
    X_car_moved = X[car] + np.array([1.5, 0.0, 0.0])  # the car slid 1.5 m sideways
    p1[car] = cov.project(cov.to_next_frame(T, X_car_moved), K)
    thresh = 0.0025 * W
    err = np.linalg.norm(cov.project(cov.to_next_frame(T, X), K) - p1, axis=1)
    assert err[car].min() > 3 * thresh and err[~car].max() < 1e-9   # the fixture is clean
    assert diag.ego_inconsistent_share(X, p1, T, K, thresh) == pytest.approx(0.5)
    assert diag.ego_inconsistent_share(X[~car], p1[~car], T, K, thresh) == pytest.approx(0.0)


def test_bucket_occupancy_hand_fixture():
    # 1600 x 600 image, grid (6 rows, 16 cols) -> 100 x 100 px cells.
    pts = np.array([[50.0, 50.0],      # row 0, col 0
                    [60.0, 70.0],      # row 0, col 0 again
                    [150.0, 50.0],     # row 0, col 1
                    [1550.0, 550.0],   # row 5, col 15
                    [820.0, 330.0]])   # row 3, col 8
    assert int(diag.bucket_occupancy(pts, 1600, 600, grid=(6, 16))) == 4
    assert int(diag.bucket_occupancy(pts, 1600, 600)) == 4
    assert int(diag.bucket_occupancy(pts[:2], 1600, 600)) == 1
    assert int(diag.bucket_occupancy(np.zeros((0, 2)), 1600, 600)) == 0
