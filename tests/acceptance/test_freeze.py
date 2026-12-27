"""Acceptance tests for the freeze and the hash-checked runner gate (svo.freeze).

Rule: parameters are chosen on tuning data only; report sequences may
run only with the exact frozen configuration.

- TUNING: 03, 04 (smoke only), 06, and 00 frames [0, 1500). REPORT: 01, 02, 05, 07, 08, 09, 10.
  00 frames >= 1500 are unused: always refused.
- REQUIRED_KEYS must be present in any config: front_end, n_min_inliers, fallback, sigma_px,
  sigma_d, nees_window, k_t_fit.
- config_hash(cfg) -> sha256 hex of the canonical JSON (sorted keys, no whitespace variance).
  Any value change, anywhere in the config, changes the hash.
- write_frozen(cfg, path) writes {"config": cfg, "hash": config_hash(cfg)}.
- check_run(seq, cfg, frozen_path, frames=None) -> None or raises FrozenConfigError.
"""
import json

import pytest

fz = pytest.importorskip("svo.freeze")


def cfg(**over):
    c = {"front_end": "classical", "n_min_inliers": 30, "fallback": "constant_velocity",
         "sigma_px": 0.6, "sigma_d": 0.4, "nees_window": 10, "k_t_fit": "tuning_median",
         "bucket_grid": [4, 12], "ransac": {"thresh_frac": 0.0016, "iters": 200}}
    c.update(over)
    return c


def test_required_keys():
    assert set(fz.REQUIRED_KEYS) >= {"front_end", "n_min_inliers", "fallback", "sigma_px",
                                     "sigma_d", "nees_window", "k_t_fit"}
    bad = cfg()
    del bad["sigma_d"]
    with pytest.raises(ValueError):
        fz.config_hash(bad)


def test_hash_is_canonical_and_sensitive():
    a = cfg()
    b = json.loads(json.dumps(a))
    b = dict(reversed(list(b.items())))
    assert fz.config_hash(a) == fz.config_hash(b)
    assert fz.config_hash(a) != fz.config_hash(cfg(sigma_d=0.41))
    assert fz.config_hash(a) != fz.config_hash(cfg(ransac={"thresh_frac": 0.0016, "iters": 201}))
    assert fz.config_hash(a) != fz.config_hash(cfg(front_end="aliked_lightglue"))


def test_report_sequences_need_the_frozen_config(tmp_path):
    p = tmp_path / "frozen-v1.json"
    with pytest.raises(fz.FrozenConfigError):
        fz.check_run("05", cfg(), p)                 # nothing frozen yet
    fz.write_frozen(cfg(), p)
    assert json.loads(p.read_text())["hash"] == fz.config_hash(cfg())
    fz.check_run("05", cfg(), p)                     # exact match: allowed
    for seq in ("01", "02", "07", "08", "09", "10"):
        with pytest.raises(fz.FrozenConfigError):
            fz.check_run(seq, cfg(sigma_px=0.7), p)  # any change: refused


def test_tuning_sequences_always_allowed(tmp_path):
    p = tmp_path / "frozen-v1.json"
    for seq in ("03", "04", "06"):
        fz.check_run(seq, cfg(sigma_px=9.9), p)
    fz.check_run("00", cfg(sigma_px=9.9), p, frames=(0, 1500))


def test_sequence_00_beyond_frame_1500_is_never_used(tmp_path):
    p = tmp_path / "frozen-v1.json"
    fz.write_frozen(cfg(), p)
    for frames in ((1500, 2000), (1000, 1501), None):
        with pytest.raises(fz.FrozenConfigError):
            fz.check_run("00", cfg(), p, frames=frames)
