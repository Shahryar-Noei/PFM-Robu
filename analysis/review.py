"""Additional analyses of selection and drop, on the stored scores and outcomes.

Same aggregation as the main results (seed-averaged values, per-setting statistics per classifier,
equal weight per classifier, tasks, targets within task and validation centres within target) and
the same hierarchical bootstrap draws (2,000 replicates, seed 20261126).

- validation drop as a score (validation MCC minus source-reference MCC);
- within-setting variance of the endpoints;
- fixed-encoder baselines chosen without target outcomes (leave one task out, leave one target out);
- selection among the five encoders with the highest average target MCC (a subset chosen using
  target outcomes);
- tasks without TCGA data;
- single-seed results.

Run from the repository root: ``python -m analysis.review``. Outputs: ``review/*.csv``.
"""

from __future__ import annotations

import csv

import numpy as np

from analysis import bootstrap as checks
from analysis import encoder_level as fel
from analysis import endpoints as base
from analysis import paths
from analysis import selection as rb
from analysis.paired_comparisons import selection_values

OUT = paths.RESULTS / "review"
REV = paths.STATS
NEW = "smaller_validation_drop"
NAMES = {
    "biological_boundary_margin": "SBBM",
    "within_mean": "WBM",
    "pathorob_ri": "RI",
    "validation_mcc": "Validation MCC",
    "literature__validation__leep__source_temperature": "LEEP (S-cal)",
    "validation_confidence__validation_temperature": "Confidence (V-cal)",
    "source_reference_mcc": "Source-reference MCC",
    NEW: "Smaller validation drop",
    "random": "Uniform random choice",
}
MAIN5 = [
    "biological_boundary_margin",
    "within_mean",
    "pathorob_ri",
    "validation_mcc",
    "literature__validation__leep__source_temperature",
]
TOP5 = ["uni2-h", "h-optimus-0", "h0-mini", "genbio-pathfm", "kaiko-vitb8"]
DROP_EPS = ("negative_drop_rho", "source_adjusted_rho", "retention_rho")
COMBINED = 3


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def ci(draws):
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return dict(ci_low=float(lo), ci_high=float(hi))


def load():
    data = rb.load_data()
    m = data["metrics"]
    new = (
        data["scores"][:, :, m.index("validation_mcc")]
        - data["scores"][:, :, m.index("source_reference_mcc")]
    )
    data["scores"] = np.concatenate([data["scores"], new[:, :, None]], axis=2)
    data["metrics"] = m + [NEW]
    return data


# ------------------------------------------------------------------ shared building blocks
def drop_endpoints(data, metrics, seed=None):
    """setting x head x metric x (smaller drop, source-adjusted, retention), per-setting Spearman."""
    pick = (lambda a: a.mean(-1)) if seed is None else (lambda a: a[..., seed])
    S, T, sc = pick(data["source"]), pick(data["target"]), pick(data["scores"])
    idx = [data["metrics"].index(k) for k in metrics]
    out = np.full((106, 3, len(metrics), 3), np.nan)
    for s in range(106):
        for h in range(3):
            r, _, _ = base.endpoint_values(sc[s, h, idx], S[s, h], T[s, h])
            out[s, h] = np.stack([r[e] for e in DROP_EPS], axis=-1)
    return out


def selection(data, methods, seed=None):
    if seed is None:
        return selection_values(data, methods)
    T, sc = data["target"][..., seed], data["scores"][..., seed]
    values = np.full((106, 3, len(methods), 3), np.nan)
    for s in range(106):
        for h in range(3):
            for m, method in enumerate(methods):
                x = np.zeros(10) if method == "random" else sc[s, h, data["metrics"].index(method)]
                values[s, h, m] = rb.selection_stats(x, T[s, h])
    return values


def subset_summary(values, data, contexts):
    """Per-setting equal-head means summarised over a subset of settings with its own hierarchical draws."""
    ids = [data["contexts"].index(c) for c in sorted(contexts)]
    point_w, draws = checks.weights(sorted(contexts))
    v = values[ids].mean(axis=1)  # equal-head mean per setting
    return np.tensordot(point_w, v, axes=(0, 0)), np.tensordot(draws, v, axes=(1, 0))


def reduction(point, draws, m, r):
    """Regret reduction of method index m relative to method index r (regret is endpoint 2)."""
    est = (point[r, 2] - point[m, 2]) / point[r, 2]
    return est, ci((draws[:, r, 2] - draws[:, m, 2]) / draws[:, r, 2])


# ------------------------------------------------------------------ Validation drop as a score
def validation_drop(data):
    rows = []
    metrics = [NEW, *MAIN5]
    point, draws, _ = rb.aggregate_array(drop_endpoints(data, metrics), data)
    stored = {
        (r["metric"], r["endpoint"]): r
        for r in read(REV / "bootstrap/bootstrap_ci.csv")
        if r["head"] == "combined"
    }
    for k in MAIN5:  # equals the stored drop results of analysis.bootstrap
        for e, ep in enumerate(DROP_EPS[:2]):
            assert (
                abs(point[COMBINED, metrics.index(k), e] - float(stored[k, ep]["estimate"])) < 1e-12
            )
            assert (
                abs(
                    ci(draws[:, COMBINED, metrics.index(k), e])["ci_low"]
                    - float(stored[k, ep]["ci_low"])
                )
                < 1e-12
            )
    for m, k in enumerate(metrics):
        for e, ep in enumerate(DROP_EPS):
            rows.append(
                dict(
                    analysis="drop_endpoint",
                    score=NAMES[k],
                    endpoint=ep,
                    estimate=point[COMBINED, m, e],
                    **ci(draws[:, COMBINED, m, e]),
                )
            )
    for other in ("validation_mcc", "pathorob_ri"):
        o = metrics.index(other)
        for e, ep in enumerate(DROP_EPS[:2]):
            rows.append(
                dict(
                    analysis="paired_difference",
                    score=f"{NAMES[NEW]} - {NAMES[other]}",
                    endpoint=ep,
                    estimate=point[COMBINED, 0, e] - point[COMBINED, o, e],
                    **ci(draws[:, COMBINED, 0, e] - draws[:, COMBINED, o, e]),
                )
            )
    # per task (as the per-task table: own hierarchical draws within the task)
    values = drop_endpoints(data, [NEW, "validation_mcc"])
    published = {(r["task"], r["metric"]): r for r in read(REV / "final/drop_by_task.csv")}
    for task in rb.TASK_ORDER:
        ctx = [c for c in data["contexts"] if c[0] == task]
        p, d = subset_summary(values, data, ctx)
        assert abs(p[1, 0] - float(published[task, "validation_mcc"]["negative_drop_rho"])) < 1e-12
        assert (
            abs(ci(d[:, 1, 0])["ci_low"] - float(published[task, "validation_mcc"]["ci_low"]))
            < 1e-12
        )
        rows.append(
            dict(
                analysis="per_task_smaller_drop",
                score=NAMES[NEW],
                endpoint=task,
                estimate=p[0, 0],
                **ci(d[:, 0, 0]),
            )
        )
    # selection
    methods = [NEW, "validation_mcc", "random"]
    p, d, _ = rb.aggregate_array(selection(data, methods), data)
    p, d = p[COMBINED], d[:, COMBINED]
    sel = {
        (r["metric"], r["endpoint"]): r
        for r in read(REV / "selection/selection_ci.csv")
        if r["head"] == "combined"
    }
    assert (
        abs(ci(d[:, 1, 0])["ci_low"] - float(sel["validation_mcc", "target_rho"]["ci_low"])) < 1e-12
    )
    for e, ep in enumerate(("selection_rho", "best_selection", "regret")):
        rows.append(
            dict(
                analysis="selection",
                score=NAMES[NEW],
                endpoint=ep,
                estimate=p[0, e],
                **ci(d[:, 0, e]),
            )
        )
    est, c = reduction(p, d, 0, 2)
    rows.append(
        dict(analysis="selection", score=NAMES[NEW], endpoint="regret_reduction", estimate=est, **c)
    )
    # encoder level (BCa, settings within tasks, seed 20261127), as the encoder-level table
    fel.SCORES = {
        "biological_boundary_margin": "SBBM",
        "within_mean": "WBM",
        "pathorob_ri": "RI",
        "validation_mcc": "Validation MCC",
        NEW: NAMES[NEW],
    }
    for r in fel.encoder_level(data):
        if r["kind"] == "correlation" and r["score"] in (
            NAMES[NEW],
            "Validation MCC",
            "SBBM",
            "RI",
        ):
            rows.append(
                dict(
                    analysis="encoder_level",
                    score=r["score"],
                    endpoint=r["endpoint"],
                    estimate=r["estimate"],
                    ci_low=r["ci_low"],
                    ci_high=r["ci_high"],
                )
            )
    return write("validation_drop.csv", rows)


# ------------------------------------------------------------------ Within-setting variance
def within_setting_variance(data):
    rows = []
    # (a) existing REML fits
    vn = read(REV / "final/variance_nested.csv")
    var = {(r["task"], r["head"], r["endpoint"], r["component"]): float(r["variance"]) for r in vn}
    with np.load(REV / "final/variance_nested_bootstrap.npz") as z:
        comps = list(z["components"])
        boot = {t: z[f"{t}_variance"] for t in rb.TASK_ORDER}  # B x endpoint x head x component
        eps = list(z["endpoints"])
    heads = ("linear", "rbf_svm", "mlp")

    def stats(
        v,
    ):  # v[..., component] variances -> encoder+interaction share, encoder-seed share, implied ratio
        total = v.sum(-1)
        ge = v[..., comps.index("encoder")] + v[..., comps.index("interaction")]
        es = v[..., comps.index("encoder_seed")]
        return np.stack([ge / total, es / total, ge / (ge + es / 5)], axis=-1)

    for e, ep in enumerate(eps):
        pt = np.mean(
            [
                np.mean([stats(np.array([var[t, h, ep, c] for c in comps])) for h in heads], axis=0)
                for t in rb.TASK_ORDER
            ],
            axis=0,
        )
        bt = np.mean([stats(boot[t][:, e]).mean(axis=1) for t in rb.TASK_ORDER], axis=0)  # B x 3
        for i, q in enumerate(
            (
                "encoder_plus_interaction_share",
                "encoder_specific_seed_share",
                "implied_five_seed_reliability",
            )
        ):
            rows.append(
                dict(
                    part="a_reml",
                    endpoint=ep,
                    task="equal-task mean",
                    quantity=q,
                    estimate=pt[i],
                    **ci(bt[:, i]),
                )
            )
    rel = {
        (r["task"], r["head"], r["endpoint"]): float(r["nested_implied_five_seed"])
        for r in read(REV / "final/variance_reliability_comparison.csv")
    }
    for ep in eps:  # equals the stored equal-task implied reliability
        pub = np.mean([np.mean([rel[t, h, ep] for h in heads]) for t in rb.TASK_ORDER])
        mine = next(
            r
            for r in rows
            if r["endpoint"] == ep and r["quantity"] == "implied_five_seed_reliability"
        )["estimate"]
        assert abs(pub - mine) < 1e-9, (ep, pub, mine)
    # (b) decomposition conditional on the setting; (c) within-setting SD across encoders
    S, T = data["source"].mean(-1), data["target"].mean(-1)
    for ep, y in (("target_mcc", T), ("drop", S - T)):
        c = y - y.mean(axis=-1, keepdims=True)  # setting x head x encoder, centred within setting
        sd = y.std(axis=-1, ddof=1).mean(axis=1)  # equal-head mean of the across-encoder SD
        w, B = data["weights"], data["bootstrap"]
        rows.append(
            dict(
                part="c_within_setting_sd",
                endpoint=ep,
                task="equal-task mean",
                quantity="sd_across_encoders",
                estimate=float(w @ sd),
                **ci(B @ sd),
            )
        )

        def share(weights):
            """Equal-task (task weight = total weight) mean over heads of the encoder share of centred variance."""
            out, tw = 0.0, 0.0
            per_task = {}
            for task in rb.TASK_ORDER:
                ids = [i for i, cx in enumerate(data["contexts"]) if cx[0] == task]
                wt = weights[ids]
                if wt.sum() <= 0:
                    continue
                wn = wt / wt.sum()
                cs = c[ids]  # n x head x encoder
                m = np.tensordot(wn, cs, axes=(0, 0))  # head x encoder: encoder main effect
                total = np.tensordot(wn, (cs**2).sum(-1), axes=(0, 0))  # head
                frac = float(((m**2).sum(-1) / total).mean())
                per_task[task] = frac
                out += wt.sum() * frac
                tw += wt.sum()
            return out / tw, per_task

        est, per_task = share(w)
        bs = np.array([share(B[b])[0] for b in range(len(B))])
        rows.append(
            dict(
                part="b_conditional_on_setting",
                endpoint=ep,
                task="equal-task mean",
                quantity="encoder_share",
                estimate=est,
                **ci(bs),
            )
        )
        rows.append(
            dict(
                part="b_conditional_on_setting",
                endpoint=ep,
                task="equal-task mean",
                quantity="encoder_x_setting_share",
                estimate=1 - est,
                **ci(1 - bs),
            )
        )
        for task, v in per_task.items():
            rows.append(
                dict(
                    part="b_conditional_on_setting",
                    endpoint=ep,
                    task=task,
                    quantity="encoder_share",
                    estimate=v,
                )
            )
    return write("within_setting_variance.csv", rows)


# ------------------------------------------------------------------ Fixed-encoder baselines chosen without target outcomes
def fixed_choice_values(data, chooser):
    """Selection values when, in setting s, the encoder chooser(s) is always selected."""
    T = data["target"].mean(-1)
    values = np.full((106, 3, 1, 3), np.nan)
    for s in range(106):
        x = np.zeros(10)
        x[chooser(s)] = 1
        for h in range(3):
            values[s, h, 0] = rb.selection_stats(x, T[s, h])
    values[..., 0] = np.nan
    return values


def fixed_baselines(data):
    rows = []
    T = data["target"].mean(-1)
    regret = (T.max(-1, keepdims=True) - T).mean(axis=1)  # setting x encoder, equal-head mean
    w, ctx, models = data["weights"], data["contexts"], data["models"]
    task_of = np.array([c[0] for c in ctx])
    task_regret = {
        t: np.tensordot(w[task_of == t] / w[task_of == t].sum(), regret[task_of == t], axes=(0, 0))
        for t in rb.TASK_ORDER
    }
    loto = {
        t: int(np.argmin(np.mean([task_regret[u] for u in rb.TASK_ORDER if u != t], axis=0)))
        for t in rb.TASK_ORDER
    }
    for t, m in loto.items():
        rows.append(
            dict(
                analysis="loto_choice",
                baseline="leave-one-task-out",
                score=t,
                endpoint="chosen_encoder",
                estimate=models[m],
            )
        )

    def lo_target(s):
        task, target, _ = ctx[s]
        ids = [i for i, c in enumerate(ctx) if c[0] == task and c[1] != target]
        wi = w[ids] / w[ids].sum()
        return int(np.argmin(wi @ regret[ids]))

    choices = [lo_target(s) for s in range(106)]
    counts = {models[m]: choices.count(m) for m in sorted(set(choices))}
    for k, v in counts.items():
        rows.append(
            dict(
                analysis="lotgo_choice_counts",
                baseline="leave-one-target-out",
                score=k,
                endpoint="settings",
                estimate=v,
            )
        )
    compare = [
        "within_mean",
        "biological_boundary_margin",
        "validation_mcc",
        "literature__validation__leep__source_temperature",
        "random",
    ]
    ref = selection_values(data, compare)
    for name, chooser in (
        ("leave-one-task-out", lambda s: loto[ctx[s][0]]),
        ("leave-one-target-out", lambda s: choices[s]),
    ):
        values = np.concatenate([fixed_choice_values(data, chooser), ref], axis=2)
        p, d, _ = rb.aggregate_array(values, data)
        p, d = p[COMBINED], d[:, COMBINED]
        for e, ep in ((1, "best_selection"), (2, "regret")):
            rows.append(
                dict(
                    analysis="baseline",
                    baseline=name,
                    score=name,
                    endpoint=ep,
                    estimate=p[0, e],
                    **ci(d[:, 0, e]),
                )
            )
        est, c = reduction(p, d, 0, len(compare))
        rows.append(
            dict(
                analysis="baseline",
                baseline=name,
                score=name,
                endpoint="regret_reduction",
                estimate=est,
                **c,
            )
        )
        for j, k in enumerate(compare[:-1], start=1):
            rows.append(
                dict(
                    analysis="paired_regret",
                    baseline=name,
                    score=f"{NAMES[k]} - {name}",
                    endpoint="regret",
                    estimate=p[j, 2] - p[0, 2],
                    **ci(d[:, j, 2] - d[:, 0, 2]),
                )
            )
    return write("fixed_baselines.csv", rows)


# ------------------------------------------------------------------ Selection among the five strongest encoders
def top_five_encoders(data):
    keep = [data["models"].index(m) for m in TOP5]
    S, T, sc = (data[k].mean(-1)[..., keep] for k in ("source", "target", "scores"))
    methods = [
        "biological_boundary_margin",
        "within_mean",
        "pathorob_ri",
        "validation_mcc",
        "literature__validation__leep__source_temperature",
        "validation_confidence__validation_temperature",
        "source_reference_mcc",
        "random",
    ]
    values = np.full((106, 3, len(methods), 4), np.nan)  # rho, best, regret, smaller-drop rho
    for s in range(106):
        for h in range(3):
            for m, k in enumerate(methods):
                x = np.zeros(len(keep)) if k == "random" else sc[s, h, data["metrics"].index(k)]
                values[s, h, m, :3] = rb.selection_stats(x, T[s, h])
                if k != "random":
                    values[s, h, m, 3] = checks.finite_rho(x, T[s, h] - S[s, h])
    p, d, _ = rb.aggregate_array(values, data)
    p, d = p[COMBINED], d[:, COMBINED]
    rows = []
    for m, k in enumerate(methods):
        for e, ep in enumerate(("selection_rho", "best_selection", "regret", "smaller_drop_rho")):
            if np.isfinite(p[m, e]):
                rows.append(dict(score=NAMES[k], endpoint=ep, estimate=p[m, e], **ci(d[:, m, e])))
        if k != "random":
            est, c = reduction(p, d, m, len(methods) - 1)
            rows.append(dict(score=NAMES[k], endpoint="regret_reduction", estimate=est, **c))
    return write("top_five_encoders.csv", rows)


# ------------------------------------------------------------------ Tasks without TCGA data
def non_tcga_tasks(data):
    sel = selection(data, MAIN5)
    drop = drop_endpoints(data, MAIN5)
    values = np.concatenate(
        [sel[..., [0, 2]], drop[..., :2]], axis=-1
    )  # rho, regret, smaller drop, source-adjusted
    rows = []
    subsets = {
        "lymph node (no TCGA)": ("camelyon",),
        "lymph node + ovarian (ovarian patches are from TCGA)": ("camelyon", "histopantum_ovarian"),
        "renal (TCGA + Helsinki)": ("ccrcc",),
    }
    for label, tasks in subsets.items():
        ctx = [c for c in data["contexts"] if c[0] in tasks]
        p, d = subset_summary(values, data, ctx)
        for m, k in enumerate(MAIN5):
            for e, ep in enumerate(
                ("selection_rho", "regret", "smaller_drop_rho", "source_adjusted_rho")
            ):
                rows.append(
                    dict(
                        subset=label,
                        settings=len(ctx),
                        score=NAMES[k],
                        endpoint=ep,
                        estimate=p[m, e],
                        **ci(d[:, m, e]),
                    )
                )
    return write("non_tcga_tasks.csv", rows)


# ------------------------------------------------------------------ Single seed
def defined_point(values, contexts):
    """Point estimate as endpoints.aggregate(): mean of defined values for validation centres within targets,
    targets within tasks, then classifiers within task, then tasks. values: setting x head x ... ."""

    def mean_defined(x):
        x = np.asarray(x, dtype=float)
        ok = np.isfinite(x)
        return np.where(
            ok.any(0), np.nansum(np.where(ok, x, 0), 0) / np.maximum(ok.sum(0), 1), np.nan
        )

    tasks = []
    for task in rb.TASK_ORDER:
        heads = []
        for h in range(values.shape[1]):
            targets = sorted({c[1] for c in contexts if c[0] == task})
            heads.append(
                mean_defined(
                    [
                        mean_defined(
                            [
                                values[i, h]
                                for i, c in enumerate(contexts)
                                if c[0] == task and c[1] == t
                            ]
                        )
                        for t in targets
                    ]
                )
            )
        tasks.append(mean_defined(heads))
    return mean_defined(tasks)


def single_seed(data):
    per_seed, undefined = [], []
    for seed in range(5):
        v = np.concatenate(
            [selection(data, MAIN5, seed), drop_endpoints(data, MAIN5, seed)[..., :1]], axis=-1
        )
        undefined.append(
            np.isnan(v).sum(axis=(0, 1))
        )  # setting x head cells with an undefined correlation
        per_seed.append(defined_point(v, data["contexts"]))
    per_seed, undefined = (
        np.array(per_seed),
        np.array(undefined),
    )  # seed x metric x (rho, best, regret, drop)
    full_sel = rb.aggregate_array(selection(data, MAIN5), data)[0][COMBINED]
    full_drop = rb.aggregate_array(drop_endpoints(data, MAIN5), data)[0][COMBINED]
    full = np.concatenate([full_sel, full_drop[:, :1]], axis=-1)
    v = np.concatenate([selection(data, MAIN5), drop_endpoints(data, MAIN5)[..., :1]], axis=-1)
    assert np.allclose(defined_point(v, data["contexts"]), full, atol=1e-12)
    rows = []
    for m, k in enumerate(MAIN5):
        for e, ep in enumerate(("selection_rho", "best_selection", "regret", "smaller_drop_rho")):
            v = per_seed[:, m, e]
            rows.append(
                dict(
                    score=NAMES[k],
                    endpoint=ep,
                    seed_mean=float(v.mean()),
                    seed_min=float(v.min()),
                    seed_max=float(v.max()),
                    seed_averaged=float(full[m, e]),
                    undefined_cells_max_over_seeds=int(undefined[:, m, e].max()),
                    **{f"seed{i}": float(x) for i, x in enumerate(v)},
                )
            )
    return write("single_seed.csv", rows)


def main():
    OUT.mkdir(exist_ok=True)
    data = load()
    for f in (
        validation_drop,
        within_setting_variance,
        fixed_baselines,
        top_five_encoders,
        non_tcga_tasks,
        single_seed,
    ):
        f(data)
        print("done", f.__name__, flush=True)


if __name__ == "__main__":
    main()
