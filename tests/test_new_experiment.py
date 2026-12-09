"""scripts/new_experiment.py: scaffold a dated study folder and add its row to the experiment index."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "new_experiment", Path(__file__).resolve().parents[1] / "scripts" / "new_experiment.py"
)
assert _spec is not None and _spec.loader is not None
new_experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(new_experiment)

INDEX = """# Experiments

| Date | Study | Status | Question | Headline | Outputs |
|---|---|---|---|---|---|
| 2026-10-28 | [old](2026-10-28_old/report.md) | done | q | h | `outputs/x/` |
<!-- new-exp: rows are added above this line -->
"""


@pytest.fixture
def root(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "README.md").write_text(INDEX)
    return tmp_path


def test_scaffolds_folder_and_index_row(root):
    sid = new_experiment.create("frailty-clock", root=root, date="2026-11-30", question="Does a per-fruit clock help?")
    assert sid == "2026-11-30_frailty-clock"
    d = root / "experiments" / sid
    for f in ("plan.md", "report.md", "submit.sh"):
        assert (d / f).is_file()
    assert (d / "tables").is_dir()
    assert (d / "tables" / ".gitkeep").is_file()
    assert "Does a per-fruit clock help?" in (d / "plan.md").read_text()
    assert f"outputs/{sid}" in (d / "submit.sh").read_text()
    index = (root / "experiments" / "README.md").read_text().splitlines()
    marker = index.index("<!-- new-exp: rows are added above this line -->")
    row = index[marker - 1]
    assert row.startswith("| 2026-11-30 | [frailty-clock](2026-11-30_frailty-clock/plan.md) | planned |")
    assert "Does a per-fruit clock help?" in row
    assert index[marker - 2].startswith("| 2026-10-28 |")  # chronological: appended after the older rows


def test_refuses_existing_study(root):
    new_experiment.create("a", root=root, date="2026-11-30")
    with pytest.raises(FileExistsError):
        new_experiment.create("a", root=root, date="2026-11-30")


@pytest.mark.parametrize("bad", ["Has Space", "UPPER", "", "../escape", "a_b"])
def test_rejects_bad_slugs(root, bad):
    with pytest.raises(ValueError):
        new_experiment.create(bad, root=root, date="2026-11-30")


def test_needs_the_index_marker(root):
    (root / "experiments" / "README.md").write_text("# Experiments\n")
    with pytest.raises(ValueError):
        new_experiment.create("a", root=root, date="2026-11-30")
    assert not (root / "experiments" / "2026-11-30_a").exists()  # nothing half-created
