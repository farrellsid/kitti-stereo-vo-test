"""The runner's tuning-only gate (svo.run.check_run).

tests/acceptance/test_freeze.py owns the rule itself once svo/freeze.py exists; this
checks that svo.run actually calls it, and that until then the runner applies the same rule
itself instead of letting a report sequence through. check_run must raise svo.run.RunRefused in
either era (FrozenConfigError is re-raised as RunRefused).
"""
import pytest

from svo import run as svo_run
from svo.vo import default_config

REPORT_SEQS = ["01", "02", "05", "07", "08", "09", "10"]


def test_tuning_sequences_are_allowed(tmp_path):
    frozen = tmp_path / "frozen-v1.json"          # deliberately absent
    for seq in ("03", "04", "06"):
        svo_run.check_run(seq, default_config(), frames=None, frozen_path=frozen)


@pytest.mark.parametrize("seq", REPORT_SEQS)
def test_report_sequences_are_refused_without_a_frozen_config(seq, tmp_path):
    with pytest.raises(svo_run.RunRefused):
        svo_run.check_run(seq, default_config(), frames=None,
                          frozen_path=tmp_path / "frozen-v1.json")


def test_sequence_00_only_inside_the_tuning_window(tmp_path):
    frozen = tmp_path / "frozen-v1.json"
    svo_run.check_run("00", default_config(), frames=(0, 1500), frozen_path=frozen)
    svo_run.check_run("00", default_config(), frames=(200, 900), frozen_path=frozen)
    for frames in (None, (0, 1501), (1500, 2000), (1400, 1600)):
        with pytest.raises(svo_run.RunRefused):
            svo_run.check_run("00", default_config(), frames=frames, frozen_path=frozen)
