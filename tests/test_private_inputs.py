"""Public use must not depend on an implicit private dataset or comparator."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from lrn import conveyor as cv

HAS_START = Path(cv.__file__).with_name("start.py").is_file()
HAS_V5 = Path(cv.__file__).with_name("residual.py").is_file()


@pytest.fixture
def release_file(tmp_path):
    path = tmp_path / "chosen-data.npz"
    np.savez(path, segment_start=[0], segment_count=[3], object_type_code=[1],
             split_label=["train"], time_s=[0.0, 0.1, 0.2], centers=np.zeros((3, 3)),
             quality=np.ones(3), belt_state_code=[1])
    return path


def test_release_requires_explicit_file_and_reads_it(release_file):
    with pytest.raises(ValueError, match="--release-data"):
        cv.load_release()
    takes = cv.dataset_loader("release", release_file)("balls", "train")
    assert len(takes) == 1 and takes[0].name == "seg000" and takes[0].moving
    assert cv.dataset_loader("release", release_file)("eggs", "train") == []
    with pytest.raises(ValueError, match="file not found"):
        cv.dataset_loader("release", release_file.with_name("missing.npz"))
    with pytest.raises(ValueError, match="requires --source release"):
        cv.dataset_loader("ours", release_file)
    assert cv.dataset_loader("ours") is cv.load


def test_comparator_uses_only_supplied_files(tmp_path):
    module = tmp_path / "chosen_model.py"
    module.write_text("def load_checkpoint(path, base):\n    return (path, base)\n")
    weights = [tmp_path / "first.weights", tmp_path / "second.weights"]
    base = tmp_path / "chosen.base"
    for path in [*weights, base]:
        path.touch()
    comparator = cv.TeamModel(module, weights, base)
    assert comparator.models == [(str(p), str(base)) for p in weights]
    assert comparator.name == "team_reference_x2"
    assert cv.predictors(["team"], [], 1.0, comparator) == [comparator]
    with pytest.raises(ValueError, match="explicit"):
        cv.predictors(["team"], [], 1.0)
    with pytest.raises(ValueError, match="at least one"):
        cv.TeamModel(module, [], base)
    with pytest.raises(ValueError, match="--team-base"):
        cv.TeamModel(module, weights, None)


def test_benchmark_cli_omits_comparator_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(cv, "bench", lambda *args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(sys, "argv", ["lrn.conveyor", "bench"])
    cv.main()
    args, kw = calls[0]
    assert "team" not in args[2]
    assert kw == dict(release_data=None, team_model=None, team_checkpoints=None, team_base=None)


def test_benchmark_cli_passes_explicit_inputs(monkeypatch, release_file):
    calls = []
    monkeypatch.setattr(cv, "bench", lambda *args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(sys, "argv", ["lrn.conveyor", "bench", "--source", "release",
                                     "--release-data", str(release_file), "--models", "team", "const_vel",
                                     "--team-model", "chosen.py", "--team-checkpoints", "one.pt", "two.pt",
                                     "--team-base", "base.pt"])
    cv.main()
    args, kw = calls[0]
    assert args[2] == ["team", "const_vel"] and args[4] == "release"
    assert kw == dict(release_data=release_file, team_model=Path("chosen.py"),
                      team_checkpoints=[Path("one.pt"), Path("two.pt")], team_base=Path("base.pt"))


def test_missing_or_unused_inputs_fail_before_data_access(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Private data must not be accessed for an invalid configuration")
    monkeypatch.setattr(cv, "load", forbidden)
    with pytest.raises(ValueError, match="--release-data"):
        cv.bench("balls", "val", ["const_vel"], source="release")
    with pytest.raises(ValueError, match="--team-model"):
        cv.bench("balls", "val", ["team"])
    with pytest.raises(ValueError, match="require --models"):
        cv.bench("balls", "val", ["const_vel"], team_model=Path("unused.py"))
    with pytest.raises(ValueError, match="--release-data"):
        cv.finetune_v4(0, source="release")


def test_recorded_conveyor_tables_match_generators():
    root = Path(__file__).resolve().parent.parent
    for path in (root / "results").glob("conveyor*.json"):
        report = json.loads(path.read_text())
        generated = cv.results_md(report)
        # These two stored reports have a descriptive title suffix added at publication.
        suffix = {"conveyor_release_balls_test_e2e": ", v4wide fine-tuned end to end",
                  "conveyor_release_balls_test_start": ", v4wide with a learned start"}.get(path.stem, "")
        title, rest = generated.split("\n", 1)
        assert title + suffix + "\n" + rest == (root / "docs" / f"results_{path.stem}.md").read_text(), path


@pytest.mark.skipif(not HAS_START, reason="v4 branch only")
def test_start_training_cli_forwards_dataset(monkeypatch, release_file):
    from lrn import start
    calls = []
    monkeypatch.setattr(start, "train", lambda *args, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["lrn.start", "train", "--release-data", str(release_file)])
    start.main()
    assert calls[0]["release_data"] == release_file
    monkeypatch.setattr(start, "train_e2e", lambda *args, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["lrn.start", "e2e", "--release-data", str(release_file)])
    start.main()
    assert calls[1]["release_data"] == release_file


@pytest.mark.skipif(not HAS_START, reason="v4 branch only")
def test_start_tracks_forward_dataset(monkeypatch, release_file):
    from lrn import start
    calls = []
    def load(obj, split, path=None):
        calls.append((obj, split, path))
        return [split]
    monkeypatch.setattr(cv, "load_release", load)
    monkeypatch.setattr(cv, "belt_speed", lambda takes: 0.2)
    monkeypatch.setattr(cv, "tracks", lambda takes, dz, vb: takes)
    assert start.release_tracks("val", release_data=release_file) == (["train"], ["val"])
    assert calls == [("balls", "train", release_file), ("balls", "val", release_file)]


@pytest.mark.skipif(not HAS_V5, reason="v5 branch only")
def test_v5_training_cli_and_tracks_forward_dataset(monkeypatch, release_file):
    from lrn import residual
    calls = []
    monkeypatch.setattr(residual, "train", lambda *args, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["lrn.residual", "train", "--release-data", str(release_file)])
    residual.main()
    assert calls[0]["release_data"] == release_file
    loads = []
    def load(obj, split, path=None):
        loads.append((obj, split, path))
        return [obj]
    monkeypatch.setattr(cv, "load_release", load)
    monkeypatch.setattr(cv, "belt_speed", lambda takes: 0.2)
    monkeypatch.setattr(cv, "tracks", lambda takes, dz, vb: takes)
    assert residual.release_tracks("train", release_data=release_file) == (["balls", "eggs"], 0.2)
    assert loads == [("balls", "train", release_file), ("eggs", "train", release_file)]
