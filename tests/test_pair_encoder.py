"""scripts/run/pair_encoder.py: training pairs are unspoiled photos of one fruit, with gaps in physiological days."""

import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "pair_encoder", Path(__file__).resolve().parents[1] / "scripts" / "run" / "pair_encoder.py"
)
assert _spec is not None and _spec.loader is not None
pe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe)


def test_pairs_use_unspoiled_photos_and_physiological_gaps(synthetic_items):
    it = next(x for x in synthetic_items if x.storage == "T10" and not x.right_censored)
    xi, xj, ds = pe.pairs([it], max_gap=3.0)
    n = sum(1 for v in it.visits if v.t <= it.spoil_lo + 1e-9)
    assert len(ds) == sum(1 for a in range(n) for b in range(a + 1, n) if it.visits[b].t - it.visits[a].t <= 3.0)
    f = math.exp(-pe.EA / pe.R * (1 / (it.temp_c + 273.15) - 1 / pe.T_REF))  # colder: fewer physiological days
    assert f < 1 and np.allclose(np.sort(np.unique(np.round(ds / f, 4))), [1.0, 2.0, 3.0])
