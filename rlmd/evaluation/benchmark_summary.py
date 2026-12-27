"""Paired, target-stratified summaries for the 3D robustness experiment."""
from itertools import product

import numpy as np


_STAGES = {"initial": "Initial sphere", "aligned": "Aligned sphere"}
_METHODS = {
    "surface": "Surface",
    "rl": "RL + refinement",
    "guarded_surface": "Guarded surface",
    "guarded_rl": "Guarded RL",
}
_NAMES = _STAGES | _METHODS
_LEVELS = {2: 162, 3: 642}
_METRICS = ("chamfer_sym", "normal_sym", "p95", "crossings", "sharp_edges", "min_quality", "seconds")


def _grid(rows):
    indexed = {}
    for row in rows:
        key = row["family"], int(row["seed"]), int(row["subdivisions"]), row["method"]
        if key in indexed:
            raise ValueError(f"Duplicate run {key}")
        if key[0] == "torus" or key[2] not in _LEVELS or key[3] not in _NAMES:
            raise ValueError(f"Unexpected run in main benchmark {key}")
        indexed[key] = row
    if not indexed:
        raise ValueError("No benchmark runs")

    families = sorted({key[0] for key in indexed})
    seeds = sorted({key[1] for key in indexed})
    present = {key[3] for key in indexed}
    methods = [m for m in _STAGES if m in present] + list(_METHODS)
    keys = list(product(families, seeds, _LEVELS, methods))
    for key in keys:
        if key not in indexed:
            raise ValueError(f"Missing run {key}")

    # One balanced family × seed × resolution array per method and metric.
    shape = (len(families), len(seeds), len(_LEVELS))
    data = {}
    for method in methods:
        group = [indexed[key] for key in keys if key[-1] == method]
        stats = {}
        for name in ("failed", "fallback", "rejected", "proposal_weight", *_METRICS):
            values = [row.get(name) for row in group]
            numbers = [np.nan if x in (None, "") else float(x) for x in values]
            stats[name] = np.array(numbers).reshape(shape)
        if not np.isin(stats["failed"], [0, 1]).all():
            raise ValueError("Each run needs a binary failed flag")
        stats["fallback"] = stats["fallback"] == 1
        stats["failed"] = ((stats["failed"] == 1) | stats["fallback"]
                           | ~np.isfinite(stats["chamfer_sym"]))
        data[method] = stats
    return families, seeds, data


def _paired(a, b):
    """Equal family weights, then equal targets, then paired resolutions.

    Row zero is the point estimate. Each other row is one bootstrap replicate.
    """
    pairs = np.stack((a, b), axis=-1)
    valid = np.isfinite(pairs).all(axis=-1)
    counts = valid.sum(axis=2)
    totals = np.where(valid[..., None], pairs, 0.).sum(axis=2)
    rng = np.random.default_rng(42)
    means = np.zeros((5001, 2))
    for family, n in zip(totals, counts):
        if not n.any():
            return valid.sum(), np.full_like(means, np.nan)
        targets = family[n > 0] / n[n > 0, None]
        means[0] += targets.mean(axis=0)
        draws = rng.integers(len(targets), size=(5000, len(targets)))
        means[1:] += targets[draws].mean(axis=1)
    return valid.sum(), means / len(totals)


def _interval(values, fmt):
    if not np.isfinite(values[0]):
        return "n/a"
    if not np.isfinite(values[1:]).all():
        return f"{values[0]:{fmt}} [n/a]"
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return f"{values[0]:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def _mean(values):
    scores = values[np.isfinite(values)]
    return f"{scores.mean():.4g}" if len(scores) else "n/a"


def summarize(rows: list[dict]) -> str:
    """Summarize numeric or CSV rows, excluding the separate torus experiment."""
    families, seeds, data = _grid(rows)
    n = len(families) * len(seeds)
    lines = [
        "## Robustness results", "",
        f"{n} generated targets across {len(families)} families, each evaluated at 162 and "
        f"642 source vertices, give {2*n} fits per method. Seeds were {', '.join(map(str, seeds))}.",
        "",
        "| Method | Failed | Fallbacks | Scored | Chamfer | Normal | P95 | Crossings | Folds | Min quality | Seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, stats in data.items():
        name = _NAMES[method]
        scored = np.isfinite(stats["chamfer_sym"]).sum()
        means = " | ".join(_mean(stats[k]) for k in _METRICS)
        lines.append(f"| {name} | {stats['failed'].sum()} | {stats['fallback'].sum()} | {scored} | {means} |")
    lines += [
        "",
        "Failures include geometric failures, fallbacks and missing Chamfer scores. "
        "The scored column counts finite Chamfer values. Metric means include all finite measurements, "
        "even for failed fits. Chamfer is the symmetric mean squared distance. P95 is the "
        "95th percentile of target-to-fit distances. Folds count edges with adjacent normals "
        "over 90° apart. Min quality averages the worst triangle quality per fit.",
    ]
    for method in ("guarded_surface", "guarded_rl"):
        rejected = data[method]["rejected"]
        known = rejected[np.isfinite(rejected)]
        if len(known):
            lines += ["", f"{_NAMES[method]} rejected {int(known.sum())} refinement checkpoints "
                      f"across {len(known)} runs. The share of runs with rejections was "
                      f"{np.count_nonzero(known)/len(known):.1%}."]
    weights = data["guarded_rl"]["proposal_weight"]
    if np.isfinite(weights).any():
        lines += ["", f"Guarded RL discarded the proposal in {(weights == 0).sum()} of "
                  f"{np.isfinite(weights).sum()} runs with recorded proposal weights."]
    lines += [
        "",
        "### Paired comparisons", "",
        "| Reference | Δ failure rate (pp) | Scored pairs | Δ Chamfer | Chamfer ratio |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    guarded = data["guarded_rl"]
    for method in ("rl", "guarded_surface"):
        ref = data[method]
        _, failures = _paired(guarded["failed"], ref["failed"])
        count, scores = _paired(guarded["chamfer_sym"], ref["chamfer_sym"])
        change = _interval(100 * (failures[:, 0] - failures[:, 1]), "+.1f")
        delta = _interval(scores[:, 0] - scores[:, 1], "+.4g")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = _interval(scores[:, 0] / scores[:, 1], ".3f")
        lines.append(f"| {_METHODS[method]} | {change} | {count}/{2*n} | {delta} | {ratio} |")
    lines += [
        "",
        "Differences subtract the reference from guarded RL. Failure changes use percentage points. "
        "Ratios divide guarded RL’s mean Chamfer by the reference mean. Negative differences "
        "and ratios below one favor guarded RL.",
        "",
        "Each target averages its two resolutions. Chamfer uses only resolutions with finite "
        "scores for both methods. We weight available targets equally within families and "
        "families equally overall. A family without paired scores makes the comparison unavailable. "
        "Brackets give 95% percentile intervals from 5,000 bootstrap draws of targets within "
        "each family (seed 42), keeping resolutions and methods together. These intervals describe "
        "variation within this procedural challenge set. They do not establish performance on real scans.",
        "",
        "### Failures and mean Chamfer by family and resolution", "",
        "Each cell shows failures / runs followed by mean Chamfer.", "",
        "| Family | Vertices | " + " | ".join(_METHODS.values()) + " |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, family in enumerate([*families, "All"]):
        for j, vertices in enumerate(_LEVELS.values()):
            idx = (i if i < len(families) else slice(None), slice(None), j)
            cells = []
            for method in _METHODS:
                stats = data[method]
                failed = stats["failed"][idx]
                cells.append(f"{failed.sum()}/{failed.size} · {_mean(stats['chamfer_sym'][idx])}")
            lines.append(f"| {family.replace('_', ' ')} | {vertices} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
