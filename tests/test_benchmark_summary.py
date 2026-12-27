from itertools import product

import numpy as np
import pytest

from rlmd.evaluation.benchmark_summary import _paired, summarize


def _runs():
    methods = {"surface": 5, "rl": 4, "guarded_surface": 1, "guarded_rl": 2}
    return [
        dict(family=family, seed=seed, subdivisions=level, method=method,
             chamfer_sym=methods[method], failed=int(method == "rl"),
             fallback=0, normal_sym=.5, sharp_edges=3, p95=1, min_quality=.2,
             seconds=2, crossings=int(method == "rl"))
        for family, seed, level, method in product(("antlers", "twisted_star"), (10, 11), (2, 3), methods)
    ]


def test_summary_includes_failed_scores_and_accepts_reordered_csv():
    rows = _runs()
    report = summarize(rows)
    assert report == summarize([{k: str(v) for k, v in r.items()} for r in reversed(rows)])
    assert "| RL + refinement | 8 | 0 | 8 | 4 |" in report
    assert "| RL + refinement | -100.0 [-100.0, -100.0] | 8/8 | -2 [-2, -2] | 0.500 " in report
    assert "| Guarded surface | +0.0 [+0.0, +0.0] | 8/8 | +1 [+1, +1] | 2.000 " in report
    assert "| twisted star | 642 | 0/2 · 5 | 2/2 · 4 |" in report


def test_crashes_count_as_failures_and_drop_only_the_missing_pair():
    rows = _runs()
    rows[3].update(failed=1, chamfer_sym="", sharp_edges="nan")
    rows[7].update(fallback=1)
    rows[1].update(chamfer_sym=88)  # high reference score without a paired fit
    report = summarize(rows)
    assert "| Guarded RL | 2 | 1 | 7 | 2 |" in report
    assert "| 7/8 | -2 [-2, -2] | 0.500 " in report


def test_guard_metadata_distinguishes_rejections_from_fallbacks():
    rows = _runs()
    rows[3].update(rejected=4, proposal_weight=0, selected="initialization")
    rows[7].update(rejected=0, proposal_weight=.5, selected="refined")
    report = summarize(rows)
    assert "Guarded RL rejected 4 refinement checkpoints across 2 runs" in report
    assert "discarded the proposal in 1 of 2 runs" in report
    assert "Guarded RL returned the initialization in 1 of 2 final selections" in report
    assert "| Guarded RL | 0 | 0 | 8 |" in report


def test_bootstrap_keeps_resolutions_together_and_stratifies_families():
    # The two resolutions average to the same score within each family.
    a = np.array([[[0., 4.], [3., 1.]], [[8., 4.], [5., 7.]]])
    b = 3 * a
    count, samples = _paired(a, b)
    assert count == 8
    assert (samples == [4., 12.]).all()
    # Dropping one entire target should not downweight its family.
    a[0, 0] = np.nan
    count, samples = _paired(a, b)
    assert count == 6
    assert (samples == [4., 12.]).all()


def test_incomplete_or_duplicate_grid_rejected():
    rows = _runs()
    with pytest.raises(ValueError, match="Duplicate run"):
        summarize([*rows, rows[0]])
    with pytest.raises(ValueError, match="Missing run"):
        summarize(rows[4:])  # all methods absent for a resolution


def test_supplemental_comparison_uses_one_match_as_reference():
    rows = _runs()
    single = [r for r in rows if r["method"] == "guarded_rl"]
    stages = [dict(r, method=m) for r in single for m in ("initial", "aligned")]
    repeated = [dict(r, method="rematch", chamfer_sym=1, failed=1, crossings=1,
                     rejected=2, proposal_weight=0) for r in single]
    report = summarize(rows + stages + repeated)
    assert "| Initial sphere | 0 |" in report and "| Aligned sphere | 0 |" in report
    assert "n/a" in next(line for line in report.splitlines() if line.startswith("| Initial sphere"))
    assert "| Guarded RL (3 matches) | 8 | 0 | 8 | 1 |" in report
    assert ("| Guarded RL (3 matches) | Guarded RL (1 match) | +100.0 [+100.0, +100.0] | "
            "8/8 | -1 [-1, -1] | 0.500 [0.500, 0.500] |") in report
    assert "| Guarded RL (1 match) | RL + refinement | -100.0" in report
    assert "| antlers | 162 | 0/2 · 5 | 2/2 · 4 | 0/2 · 1 | 0/2 · 2 | 2/2 · 1 |" in report
    assert "Guarded RL (3 matches) rejected 16 refinement checkpoints" in report
    assert "Guarded RL (3 matches) discarded the proposal in 8 of 8 runs" in report
    assert "3 matches" not in summarize(rows)
    with pytest.raises(ValueError, match="Missing run.*rematch"):
        summarize(rows + repeated[:-1])
