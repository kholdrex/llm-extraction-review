"""Controls without token probabilities in the four replication cells (REPLICATION_ADDENDUM.md)."""

import argparse
from pathlib import Path

import numpy as np

from . import replication as rep
from . import stats
from .analysis import RESAMPLES, SEED, rules_first, ties
from .controls import retrieved_disagreement
from .reanalysis import FOLDS, budget_difference
from .replication_analysis import (
    DATASETS,
    dumps,
    expected_keys,
    fatal,
    full_frame,
    load_data_sets,
    paired_difference,
    select,
    threshold_problem,
)
from .validate import check

CONTROLS = ("R", "predicted slots", "request words", "output tokens", "nearest similarity", "retrieved intents",
            "retrieved slot types")
CONTRASTS = (("L-field", "retrieved slot types"), ("L-field", "nearest similarity"), ("L-field", "no probabilities"),
             ("R+L", "L-field"))
BUDGET_CONTRASTS = (("L-field", "retrieved slot types"), ("L-field", "no probabilities"))


def control_scores(entries: list, ds: rep.Dataset) -> dict:
    rows = []
    for u, greedy, _ in entries:
        record, _ = check(greedy["text"], u.text, ds.onto)
        query = ds.retriever.vectorizer.transform([u.text])
        similarity = (ds.retriever.matrix @ query.T).toarray().ravel().max()
        intents, types = retrieved_disagreement(record, ds.retriever.nearest(u.text))
        rows.append({"predicted slots": len(record["slots"]) if record else 0, "request words": len(u.text.split()),
                     "output tokens": len(greedy["tokens"]), "nearest similarity": 1.0 - similarity,
                     "retrieved intents": intents, "retrieved slot types": types})
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def auroc_ci(s: np.ndarray, y: np.ndarray) -> dict:
    boot = stats.bootstrap(lambda i: stats.auroc(s[i], y[i]), len(y), RESAMPLES, SEED)
    return {"value": stats.auroc(s, y), "ci": stats.interval(boot)}


def cell(frame: dict, controls: dict) -> dict:
    s, y = dict(frame["scores"]), frame["wrong"]
    s.update(controls)
    s["R+L"] = rules_first(s["R"], s["L-field"])
    s["no probabilities"] = stats.out_of_fold(np.column_stack([s[c] for c in CONTROLS]), y, FOLDS, SEED)
    names = ("L-field", "D", *CONTROLS, "R+L", "no probabilities")
    tie = ties(len(y))
    return {"n": len(y), "errors": int(y.sum()),
            "auroc": {k: auroc_ci(s[k], y) for k in names},
            "contrasts": {f"{a} - {b}": paired_difference(s[a], s[b], y) for a, b in CONTRASTS},
            "review_yield": {f"{a} - {b}": budget_difference(s[a], s[b], y, tie) for a, b in BUDGET_CONTRASTS}}


def analyze(rows: list[dict], manifest: dict, data_sets: dict) -> dict:
    out = {}
    for name in DATASETS:
        ds, ids = data_sets[name], manifest["sets"][f"{name}_test"]
        for model in rep.PRIMARY:
            chosen, problems = select(rows, expected_keys("test", name, "labelled", model, ids, 1 + rep.SAMPLES))
            if fatal(problems):
                raise RuntimeError(f"{name} / {model}: {problems}")
            entries = [(ds.items[i], chosen["test", name, "labelled", model, i, 0],
                        [chosen["test", name, "labelled", model, i, k] for k in range(1, rep.SAMPLES + 1)])
                       for i in ids]
            out[f"{name} / {model}"] = cell(full_frame(entries, ds.onto), control_scores(entries, ds))
    return out


def main(argv=None, root: Path = rep.ROOT):
    parser = argparse.ArgumentParser(prog="python -m xreview.replication_controls")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = rep.load_manifest(root / "data" / "replication_manifest.json")
    data_sets = load_data_sets()
    problem = threshold_problem(root, manifest, data_sets)
    if problem:
        raise SystemExit(f"thresholds: {problem}")
    rows, _ = rep.admission([root / rep.LEDGERS[p] for p in ("dev", "test", "format")],
                            thresholds_sha=rep.sha256(root / rep.THRESHOLDS))
    args.out.write_text(dumps({"cells": analyze(rows, manifest, data_sets)}))


if __name__ == "__main__":
    main()
