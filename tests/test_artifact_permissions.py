import os
import stat

import pytest

from scripts.compare_memoryagentbench_reports import write_json_atomic as write_comparison
from scripts.run_memoryagentbench_reader import (
    atomic_append_jsonl,
    atomic_write_text,
    write_experiment_manifest,
)
from scripts.score_memoryagentbench import write_json_atomic as write_score


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits are not portable")
def assert_private_file(path):
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits are not portable")
def test_reader_control_files_are_private_and_atomic(tmp_path):
    control = tmp_path / "progress.json"
    atomic_write_text(control, '{"complete": true}\n')
    assert_private_file(control)

    predictions = tmp_path / "predictions.jsonl"
    atomic_append_jsonl(predictions, {"prediction": "private answer"})
    atomic_append_jsonl(predictions, {"prediction": "second answer"})
    assert_private_file(predictions)
    assert len(predictions.read_text(encoding="utf-8").splitlines()) == 2

    manifest = tmp_path / "manifest.json"
    write_experiment_manifest(manifest, {"schema_version": 1, "configuration": {}})
    assert_private_file(manifest)
    assert list(tmp_path.glob(".*.tmp")) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits are not portable")
def test_score_and_comparison_outputs_are_private(tmp_path):
    score = tmp_path / "score.json"
    comparison = tmp_path / "comparison.json"
    write_score(score, {"aggregate": 1})
    write_comparison(comparison, {"comparison": {"ok": True}})
    assert_private_file(score)
    assert_private_file(comparison)
    assert list(tmp_path.glob(".*.tmp")) == []
