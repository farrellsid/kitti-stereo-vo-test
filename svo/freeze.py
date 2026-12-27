"""The freeze: config hashing and the tuning-only gate. Tests:
tests/acceptance/test_freeze.py.

Rule: parameters may only be chosen on tuning data (03, 06, 04 smoke-only, 00 frames [0, 1500)).
Report sequences (01, 02, 05, 07, 08, 09, 10) and 00 frames >= 1500 may only run once a config
has been frozen, and then only with that EXACT config (any change anywhere is refused). This
makes "nothing was tuned on report data" mechanical, not a promise: svo.run calls check_run
before touching any data.

    config_hash(cfg)              -> sha256 hex of the canonical JSON (sorted keys, no
                                      whitespace variance); raises ValueError if any of
                                      REQUIRED_KEYS is missing.
    write_frozen(cfg, path)       -> writes {"config": cfg, "hash": config_hash(cfg)}
    check_run(seq, cfg, frozen_path, frames=None) -> None, or raises FrozenConfigError
"""
import hashlib
import json
from pathlib import Path

# Every config must declare these (test_freeze.test_required_keys); a config missing one of
# them cannot be hashed, let alone frozen, since the freeze is only meaningful once the
# parameters it is supposed to pin are actually present.
REQUIRED_KEYS = ("front_end", "n_min_inliers", "fallback", "sigma_px", "sigma_d",
                 "nees_window", "k_t_fit")

# Tuning data only: always allowed, regardless of config or freeze state.
TUNING_SEQS = frozenset({"03", "04", "06"})
SEQ00_TUNING_WINDOW = (0, 1500)  # half-open; 00 frames >= 1500 are never used, at all


class FrozenConfigError(RuntimeError):
    """Raised when a run would touch data it is not allowed to, given the current freeze."""


def config_hash(cfg: dict) -> str:
    """sha256 hex of the canonical JSON (sorted keys, no whitespace variance).

    Canonical means json.dumps(cfg, sort_keys=True, ...): dict key order never changes the
    hash (sort_keys recurses into nested dicts too), but any value anywhere does.
    """
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config is missing required keys: {missing}")
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_frozen(cfg: dict, path) -> None:
    """Write {"config": cfg, "hash": config_hash(cfg)} to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"config": cfg, "hash": config_hash(cfg)}, indent=2, sort_keys=True),
        encoding="utf-8")


def _seq00_frames_ok(frames) -> bool:
    if frames is None:
        return False
    lo, hi = SEQ00_TUNING_WINDOW
    start, stop = frames
    return lo <= start < stop <= hi


def check_run(seq: str, cfg: dict, frozen_path, frames=None) -> None:
    """Raise FrozenConfigError unless (seq, frames, cfg) may run.

    - Tuning sequences (03, 04, 06) and 00 frames inside [0, 1500): always allowed, whatever
      the config and whether or not anything has been frozen yet.
    - 00 frames outside [0, 1500) (including no frame range given): never allowed, even with
      the exact frozen config, because that data is never used at all.
    - Any other sequence (a report sequence): allowed only once `frozen_path` exists and
      config_hash(cfg) matches the hash recorded there exactly.
    """
    if seq in TUNING_SEQS:
        return
    if seq == "00":
        if _seq00_frames_ok(frames):
            return
        lo, hi = SEQ00_TUNING_WINDOW
        raise FrozenConfigError(
            f"sequence 00 may only run on frames inside [{lo}, {hi}); got frames={frames!r}")

    frozen_path = Path(frozen_path)
    if not frozen_path.is_file():
        raise FrozenConfigError(
            f"no frozen config at {frozen_path}; report sequence {seq} may not run until one "
            "exists (written by `python -m svo.batch freeze`)")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if config_hash(cfg) != frozen.get("hash"):
        raise FrozenConfigError(
            f"config does not match the frozen config at {frozen_path}; report sequence {seq} "
            "refused (every parameter must be chosen on tuning data only)")
