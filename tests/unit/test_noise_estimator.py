"""The noise estimators of svo/noise.py, and the deviation they implement.

The 2026-06-12 design decision (see docs/DESIGN.md) replaced the pre-registered MAD scale with
a q90 one because the LK forward-backward residual is BIMODAL: OpenCV's backward pass starts at
the forward pass's answer, so a converged track's residual sits in a spike at ~0 and only
mis-tracks populate the real error distribution. These tests pin that behaviour from both sides:

- on a clean Gaussian the two estimators agree with each other and with the truth (so the
  deviation is not a different definition of "spread", just a different quantile);
- on a spike + Gaussian mixture the MAD collapses into the spike while q90 stays within a
  factor of two of the real sigma, which is exactly the artefact and exactly why the MAD is
  kept as a LOWER BOUND rather than used;
- fit_noise reports both pairs, picks the requested one, and carries the bimodality evidence.

tests/acceptance/test_cov.py pins the covariance conventions; nothing here may contradict it.
"""
import numpy as np
import pytest

from svo import noise
from svo.vo import default_config


def test_both_estimators_recover_a_clean_gaussian():
    x = np.random.default_rng(7).normal(0.0, 0.8, 200_000)
    assert noise.mad_std(x) == pytest.approx(0.8, rel=0.02)
    assert noise.q90_std(x) == pytest.approx(0.8, rel=0.02)


def test_estimators_are_robust_to_an_outlier_tail():
    rng = np.random.default_rng(8)
    x = np.concatenate([rng.normal(0.0, 0.5, 50_000), rng.normal(0.0, 50.0, 500)])
    # 1 % of the mass 100x too wide moves neither estimator far; a plain std would double.
    assert noise.mad_std(x) == pytest.approx(0.5, rel=0.05)
    assert noise.q90_std(x) == pytest.approx(0.5, rel=0.10)
    assert np.std(x) > 2.0


def test_mad_collapses_into_the_convergence_spike_but_q90_does_not():
    """The measured artefact, reproduced: 70 % of the tracks converge to ~0 residual."""
    rng = np.random.default_rng(9)
    n = 100_000
    spike = rng.normal(0.0, 0.01, int(0.70 * n))          # LK's lk_eps-sized convergence spike
    real = rng.normal(0.0, 0.5, n - len(spike))           # the error population we want
    x = np.concatenate([spike, real])

    assert noise.mad_std(x) < 0.05                        # ~30x too small: the reported artefact
    # q90 reads the tail, so it recovers the right order of magnitude but still under-measures:
    # the 90th percentile of the mixture is only the ~67th of the real population, which is the
    # "about 0.6 sigma" the module docstring warns about (0.6 * 0.5 = 0.3).
    assert 0.25 < noise.q90_std(x) < 0.40
    assert noise.mad_std(x) < noise.q90_std(x)


def test_robust_std_dispatches_and_rejects_unknown_estimators():
    x = np.random.default_rng(10).normal(0.0, 1.0, 10_000)
    assert noise.robust_std(x, "mad") == noise.mad_std(x)
    assert noise.robust_std(x, "q90") == noise.q90_std(x)
    assert noise.robust_std(x) == noise.q90_std(x)         # q90 is the project's default
    with pytest.raises(ValueError):
        noise.robust_std(x, "stdev")


def test_empty_samples_are_nan_not_zero():
    assert np.isnan(noise.mad_std([]))
    assert np.isnan(noise.q90_std([]))
    assert np.isnan(noise.mad_std([np.nan, np.inf]))


def _fake_measurements(monkeypatch, fb, disp, tested=1000, failed=295):
    """Make fit_noise read the given residuals instead of KITTI frames."""
    class _Calib:
        K = np.array([[718.856, 0.0, 607.1928], [0.0, 718.856, 185.2157], [0.0, 0.0, 1.0]])
        baseline = 0.537

    monkeypatch.setattr(noise, "sequence_frames",
                        lambda root, seq: ([f"{seq}/l{i}.png" for i in range(5)],
                                           [f"{seq}/r{i}.png" for i in range(5)]))
    monkeypatch.setattr(noise, "read_gray", lambda p: np.zeros((376, 1241), dtype=np.uint8))
    monkeypatch.setattr(noise.sio, "load_calib", lambda p: _Calib())
    monkeypatch.setattr(noise, "frame_samples",
                        lambda *args, **kw: {"fb": fb, "disp": disp,
                                             "n_gate_tested": tested, "n_gate_failed": failed})


def test_fit_noise_reports_both_estimators_and_the_evidence(monkeypatch):
    rng = np.random.default_rng(11)
    # One frame's worth of the real shape: a convergence spike plus a wider error population.
    fb = np.concatenate([rng.normal(0.0, 0.01, (700, 2)), rng.normal(0.0, 0.5, (300, 2))])
    disp = np.concatenate([rng.normal(0.0, 0.05, 700), rng.normal(0.0, 1.5, 300)])
    _fake_measurements(monkeypatch, fb, disp)

    out = noise.fit_noise(default_config(), data_root="data", runs=[("03", (0, 5))],
                          frames_per_run=2, verbose=False)

    assert out["estimator"] == "q90" == noise.DEFAULT_ESTIMATOR
    assert out["sigma_px"] == out["sigma_px_q90"] and out["sigma_d"] == out["sigma_d_q90"]
    # The MAD is reported alongside and is the LOWER bound, as the design decision requires.
    assert out["sigma_px_mad"] < out["sigma_px_q90"]
    assert out["sigma_d_mad"] < out["sigma_d_q90"]
    # Both are the single-measurement noise, i.e. the residual's spread / sqrt(2) (the forward
    # and backward passes each contribute one), with u and v pooled.
    assert out["sigma_px_q90"] == pytest.approx(noise.q90_std(fb.reshape(-1)) / np.sqrt(2.0),
                                                rel=1e-3)
    # The bimodality evidence travels with the fit instead of being quoted from a dead session.
    assert out["fb_median_abs_px"] < out["fb_q90_abs_px"]
    assert out["fb_gate_reject_share"] == pytest.approx(0.295)
    assert out["fb_gate_tested"] == 2000            # two sampled frames
    assert out["n_track_samples"] == 2 * len(fb)
    assert out["n_disparity_samples"] == 2 * len(disp)


def test_fit_noise_can_still_be_asked_for_the_pre_registered_estimator(monkeypatch):
    rng = np.random.default_rng(12)
    fb = rng.normal(0.0, 0.3, (500, 2))
    disp = rng.normal(0.0, 0.7, 500)
    _fake_measurements(monkeypatch, fb, disp)

    out = noise.fit_noise(default_config(), data_root="data", runs=[("03", (0, 5))],
                          frames_per_run=2, verbose=False, estimator="mad")
    assert out["estimator"] == "mad"
    assert out["sigma_px"] == out["sigma_px_mad"] and out["sigma_d"] == out["sigma_d_mad"]
    # On a clean unimodal residual the two estimators agree: the deviation is about the shape
    # of THESE residuals, not about one estimator being generally larger.
    assert out["sigma_px_mad"] == pytest.approx(out["sigma_px_q90"], rel=0.10)
    with pytest.raises(ValueError):
        noise.fit_noise(default_config(), runs=[("03", (0, 5))], estimator="rms")
