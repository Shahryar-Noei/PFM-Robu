"""Load the per-seed held-out source and target MCC into encoder x setting x seed arrays."""

from __future__ import annotations

import csv

import numpy as np

from analysis import paths

FINAL = paths.FINAL
STATS = paths.STATS
HEADS = ("linear", "rbf_svm", "mlp")
TASK_ORDER = (
    "camelyon",
    "tcga",
    "ccrcc",
    "histopantum_ovarian",
    "tcgaut_lung",
    "tcgaut_breast",
    "tcgaut_brain",
    "tcgaut_endometrial",
)
DISPLAY = {
    "camelyon": "Lymph node",
    "tcga": "Pan-cancer",
    "ccrcc": "Renal",
    "histopantum_ovarian": "Ovarian",
    "tcgaut_lung": "Lung",
    "tcgaut_breast": "Breast",
    "tcgaut_brain": "Brain",
    "tcgaut_endometrial": "Endometrial",
}
ENDPOINTS = ("drop", "target_mcc")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load(path=FINAL / "seed_level_outcomes.csv"):
    """Return dict task -> dict(contexts, y) with y: endpoint x head x encoder x setting x seed."""
    rows = read_csv(path)
    assert len(rows) == 15900
    models = sorted({r["model"] for r in rows})
    assert len(models) == 10
    idx = {
        (r["head"], r["cohort"], r["target"], r["validation"], r["model"], int(r["seed"])): r
        for r in rows
    }
    contexts = sorted({(r["cohort"], r["target"], r["validation"]) for r in rows})
    assert len(contexts) == 106
    out = {}
    for task in TASK_ORDER:
        ctx = [c for c in contexts if c[0] == task]
        y = np.empty((2, 3, 10, len(ctx), 5))
        for h, head in enumerate(HEADS):
            for m, model in enumerate(models):
                for j, c in enumerate(ctx):
                    for s in range(5):
                        r = idx[(head, *c, model, s)]
                        src, tgt = float(r["source_mcc"]), float(r["target_mcc"])
                        y[0, h, m, j, s] = src - tgt
                        y[1, h, m, j, s] = tgt
        out[task] = dict(contexts=ctx, y=y)
    return out, models
