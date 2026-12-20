"""Sampling check (SAMPLING_CHECK_PROTOCOL.md): more samples per MASSIVE test request of the replication, at
temperature 1.0 with and without the server's default truncation, and six more at temperature 0.7 on a subset, scored
against the stored greedy replies."""

import argparse
import hashlib
import json
import random
import sys
import time
import uuid
from fractions import Fraction
from pathlib import Path

import numpy as np
import requests

from . import replication as rep
from . import replication_analysis as ra
from . import stats
from .analysis import RESAMPLES, SEED
from .controls import jaccard_distance
from .detectors import record_key
from .llm import OLLAMA_URL
from .validate import check

ROOT = rep.ROOT
OUT = ROOT / "results" / "sampling_check"
LEDGER = OUT / "samples.jsonl"
ANALYSIS = OUT / "analysis.json"
FREEZE = OUT / "freeze.sha256"
FROZEN = ("SAMPLING_CHECK_PROTOCOL.md", "src/xreview/sampling_check.py", *rep.FROZEN_CODE,
          "data/replication_manifest.json", rep.THRESHOLDS, rep.LEDGERS["test"], rep.LEDGERS["test"] + ".meta.jsonl")
SET = "massive_test"
SUBSET_SEED = 2029
SUBSET = 250
STORED_SAMPLES = 4
ARMS = {
    "default": {"temperature": 1.0, "seeds": tuple(range(101, 111)), "options": {}, "subset": False},
    "untruncated": {"temperature": 1.0, "seeds": tuple(range(101, 111)),
                    "options": {"top_k": 0, "top_p": 1.0, "min_p": 0.0}, "subset": False},
    "t07": {"temperature": 0.7, "seeds": tuple(range(5, 11)), "options": {}, "subset": True},
}
PRIMARY_ARMS = ("default", "untruncated")
BUDGET = 0.30
K = 10


def options(arm: str, seed: int) -> dict:
    a = ARMS[arm]
    return {"temperature": a["temperature"], "seed": seed, "num_predict": 256, "num_ctx": 4096, **a["options"]}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_problem() -> str | None:
    if not FREEZE.exists():
        return f"{FREEZE} missing"
    lines = [line.split(maxsplit=1) for line in FREEZE.read_text().splitlines()]
    if [n for _, n in lines] != list(FROZEN):
        return "freeze does not list exactly the frozen files"
    for digest, name in lines:
        if sha256(ROOT / name) != digest:
            return f"{name} changed after the freeze"
    return None


def write_freeze() -> None:
    if FREEZE.exists() or LEDGER.exists():
        raise RuntimeError("already frozen or already collected")
    OUT.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text("".join(f"{sha256(ROOT / n)}  {n}\n" for n in FROZEN))


def chat(model: str, msgs: list[dict], opts: dict) -> dict:
    start = time.perf_counter()
    body = {"model": model, "messages": msgs, "stream": False, "keep_alive": "30m", "options": opts}
    response = requests.post(OLLAMA_URL, json=body, timeout=600)
    response.raise_for_status()
    payload = response.json()
    return {"text": payload["message"]["content"], "output_tokens": payload.get("eval_count", 0),
            "seconds": time.perf_counter() - start, "done_reason": payload.get("done_reason")}


def massive():
    return rep.build("massive", rep.massive_rows())


def stored_calls(manifest: dict) -> dict:
    """The admitted success of every greedy and sampled call of the replication's MASSIVE test cells."""
    rows, problems = rep.admission([ROOT / rep.LEDGERS["test"]], thresholds_sha=sha256(ROOT / rep.THRESHOLDS))
    if problems:
        raise RuntimeError(f"replication test ledger not admitted: {dict(problems)}")
    expected = [k for m in rep.PRIMARY for k in ra.expected_keys(
        "test", "massive", "labelled", m, manifest["sets"][SET], rep.calls_per_item("test"))]
    chosen, issues = ra.select(rows, expected)
    if ra.fatal(issues):
        raise RuntimeError(f"replication test cells incomplete: {ra.fatal(issues)}")
    return chosen


def subset_ids(ids: list[str]) -> list[str]:
    chosen = set(random.Random(SUBSET_SEED).sample(ids, SUBSET))
    return [i for i in ids if i in chosen]


def plan(manifest: dict) -> list[tuple]:
    """Every expected call (arm, model, id, seed) in run order."""
    ids = manifest["sets"][SET]
    sub = subset_ids(ids)
    return [(arm, model, i, s) for arm, a in ARMS.items() for model in rep.PRIMARY
            for i in (sub if a["subset"] else ids) for s in a["seeds"]]


def row_key(r: dict) -> tuple:
    return r["arm"], r["model"], r["id"], r["seed"]


def admitted(manifest: dict) -> tuple[dict, dict]:
    """Successes and failure counts of the ledger. Every header must carry this freeze and the pinned versions, with
    one header per invocation; every row must belong to such an invocation, be in the plan and carry exactly the
    options of its arm and seed; two successes for a call or a success after three failures are refused."""
    metas, mtail = rep.read_rows(rep.meta_path(LEDGER))
    rows, tail = rep.read_rows(LEDGER)
    if tail or mtail:
        raise RuntimeError("incomplete last line in the ledger or its metadata")
    freeze, headers = FREEZE.read_text(), {}
    for h in metas:
        if h.get("freeze") != freeze or rep.environment_problem(h, rep.PRIMARY) or h["invocation"] in headers:
            raise RuntimeError(f"header not admitted: {h.get('invocation')}")
        headers[h["invocation"]] = h
    planned = set(plan(manifest))
    ok, fails = {}, {}
    for r in rows:
        k = row_key(r)
        if r["invocation"] not in headers or k not in planned or r["options"] != options(r["arm"], r["seed"]):
            raise RuntimeError(f"row not admitted: {k}")
        if r["status"] == "ok":
            if k in ok:
                raise RuntimeError(f"two successes: {k}")
            if fails.get(k, 0) >= rep.ATTEMPTS:
                raise RuntimeError(f"success after exhaustion: {k}")
            ok[k] = r
        elif k not in ok:
            fails[k] = fails.get(k, 0) + 1
    return ok, fails


def run() -> int:
    problem = freeze_problem()
    if problem:
        raise RuntimeError(problem)
    manifest = rep.load_manifest()
    stored_calls(manifest)
    info = rep.server_info(rep.PRIMARY)
    problem = rep.environment_problem(info, rep.PRIMARY)
    if problem:
        raise RuntimeError(problem)
    ds = massive()
    header = {"invocation": uuid.uuid4().hex, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **info,
              "freeze": FREEZE.read_text()}
    with rep.single_writer(LEDGER):
        rep.repair(LEDGER)
        rep.repair(rep.meta_path(LEDGER))
        ok, failures = admitted(manifest)
        done = set(ok)
        with rep.meta_path(LEDGER).open("a") as m:
            m.write(json.dumps(header) + "\n")
        msgs_cache: dict[str, list[dict]] = {}
        with LEDGER.open("a") as f:
            for k in plan(manifest):
                arm, model, item, seed = k
                while k not in done:
                    if failures.get(k, 0) >= rep.ATTEMPTS:
                        print(json.dumps({"exhausted": list(k)}))
                        return 1
                    msgs = msgs_cache.setdefault(item, rep.messages(ds, ds.items[item], "labelled"))
                    row = {"arm": arm, "model": model, "id": item, "seed": seed, "invocation": header["invocation"],
                           "options": options(arm, seed)}
                    try:
                        reply = chat(model, msgs, options(arm, seed))
                        ok = isinstance(reply["text"], str)
                    except Exception as e:
                        row.update(status="error", error=f"{type(e).__name__}: {e}")
                    else:
                        row.update(reply, status="ok" if ok else "invalid")
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    if row["status"] == "ok":
                        done.add(k)
                    else:
                        failures[k] = failures.get(k, 0) + 1
    return 0


def collected(manifest: dict) -> dict[tuple, dict]:
    """The one admitted success of every expected call; any other state stops the analysis."""
    ok, _ = admitted(manifest)
    missing = [k for k in plan(manifest) if k not in ok]
    if missing:
        raise RuntimeError(f"{len(missing)} calls missing, first {missing[0]}")
    return ok


def fields(record: dict | None) -> list[tuple]:
    key = record_key(record)
    return [] if key is None else [("intent", key[0]), *key[1]]


def field_support(greedy: dict | None, samples: list[dict | None]) -> Fraction:
    """Share of (field of the greedy record, sample) pairs in which the sample's record lacks the field; 1 when the
    greedy reply is not well-formed."""
    f = fields(greedy)
    if not f:
        return Fraction(1)
    sets = [set(fields(s)) for s in samples]
    return Fraction(sum(x not in s for x in f for s in sets), len(f) * len(sets))


def worst_field(greedy: dict | None, samples: list[dict | None]) -> Fraction:
    """Largest share of samples lacking one field of the greedy record; 1 when the greedy reply is not well-formed."""
    f = fields(greedy)
    if not f:
        return Fraction(1)
    sets = [set(fields(s)) for s in samples]
    return max(Fraction(sum(x not in s for s in sets), len(sets)) for x in f)


def disagreement(greedy: dict | None, samples: list[dict | None]) -> Fraction:
    g = record_key(greedy)
    return Fraction(sum(not (g is not None and record_key(s) == g) for s in samples), len(samples))


def jaccard(greedy: dict | None, samples: list[dict | None]) -> Fraction:
    return sum((jaccard_distance(greedy, s) for s in samples), Fraction(0)) / len(samples)


def as_array(values) -> np.ndarray:
    return np.array([float(v) for v in values])


def expected_yield(score: np.ndarray, wrong: np.ndarray, budget: float = BUDGET) -> float:
    """Wrong records among the top `budget` share by score, ties at the cut-off averaged over their order."""
    n = round(budget * len(score))
    cut = np.sort(score)[::-1][n - 1]
    above, at = score > cut, score == cut
    return float(wrong[above].sum() + (n - above.sum()) * wrong[at].sum() / at.sum())


def yield_difference(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    """Expected wrong records per 1,000 requests at the budget, a minus b; paired bootstrap recomputing the cut-off in
    every draw."""
    per = 1000 / len(y)
    boot = stats.bootstrap(lambda i: (expected_yield(a[i], y[i]) - expected_yield(b[i], y[i])) * per, len(y),
                           RESAMPLES, SEED)
    return {"value": (expected_yield(a, y) - expected_yield(b, y)) * per, "ci": stats.interval(boot)}


def decomposition(lfield: np.ndarray, d: np.ndarray, y: np.ndarray) -> dict:
    """AUROC(L-field) − AUROC(D) split into wrong–correct pairs both at D = 0 and all other pairs."""
    zw, zc = (d == 0) & y, (d == 0) & ~y
    share = zw.sum() * zc.sum() / (y.sum() * (~y).sum())
    keep = zw | zc
    tied = share * (stats.auroc(lfield[keep], y[keep]) - 0.5) if zw.any() and zc.any() else 0.0
    total = stats.auroc(lfield, y) - stats.auroc(d, y)
    return {"pairs_both_zero": float(tied), "other_pairs": float(total - tied)}


def outcome(d: dict) -> str:
    if not ra.estimable(d):
        return "incomplete"
    return "L-field better" if d["ci"][0] > 0 else "D better" if d["ci"][1] < 0 else "unresolved"


def cell(lfield: np.ndarray, y: np.ndarray, greedy: list, samples: list[list], d4: np.ndarray | None) -> dict:
    d = {k: as_array(disagreement(g, s[:k]) for g, s in zip(greedy, samples, strict=True)) for k in range(1, K + 1)}
    dk = d[K]
    other = {"FS": as_array(field_support(g, s) for g, s in zip(greedy, samples, strict=True)),
             "WF": as_array(worst_field(g, s) for g, s in zip(greedy, samples, strict=True)),
             "JD": as_array(jaccard(g, s) for g, s in zip(greedy, samples, strict=True))}
    primary = ra.paired_difference(lfield, dk, y)
    out = {
        "n": len(y), "errors": int(y.sum()),
        "auroc_L_field": stats.auroc(lfield, y), "auroc_D10": stats.auroc(dk, y),
        "L_field_minus_D10": primary, "outcome": outcome(primary),
        "auroc_D_by_k": {k: stats.auroc(d[k], y) for k in d},
        "distinct_D10": int(len(np.unique(dk))), "unanimous": int((dk == 0).sum()),
        "unanimous_wrong": int(((dk == 0) & y).sum()),
        "decomposition": decomposition(lfield, dk, y),
        "competitors": {n: {"auroc": stats.auroc(s, y), "L_field_minus": ra.paired_difference(lfield, s, y)}
                        for n, s in other.items()},
        "yield_30": {n: expected_yield(s, y) for n, s in {"L-field": lfield, "D10": dk, **other}.items()},
        "yield_30_L_field_minus_D10": yield_difference(lfield, dk, y),
        "malformed_samples": int(sum(r is None for s in samples for r in s)),
    }
    if d4 is not None:
        out["D10_minus_D4_original"] = ra.paired_difference(dk, d4, y)
        out["decomposition_D4"] = decomposition(lfield, d4, y)
    return out


def analyze() -> dict:
    problem = freeze_problem()
    if problem:
        raise RuntimeError(problem)
    manifest = rep.load_manifest()
    ds = massive()
    ids = manifest["sets"][SET]
    sub = subset_ids(ids)
    stored = stored_calls(manifest)
    ok = collected(manifest)
    parse = {}

    def record(text: str, item: str):
        if (text, item) not in parse:
            parse[(text, item)] = check(text, ds.items[item].text, ds.onto)[0]
        return parse[(text, item)]

    result = {"freeze": FREEZE.read_text(), "subset_ids": sub, "cells": {}, "arms": {}, "reference": {},
              "stops_at_length": {}, "seconds": {}}
    for model in rep.PRIMARY:
        frame = ra.greedy_frame([(ds.items[i], stored[("test", "massive", "labelled", model, i, 0)]) for i in ids],
                                ds.onto)
        lfield, y = frame["scores"]["L-field"], frame["wrong"]
        greedy = [record(stored[("test", "massive", "labelled", model, i, 0)]["text"], i) for i in ids]
        orig = [[record(stored[("test", "massive", "labelled", model, i, c)]["text"], i)
                 for c in range(1, STORED_SAMPLES + 1)] for i in ids]
        d4 = as_array(disagreement(g, s) for g, s in zip(greedy, orig, strict=True))
        result["reference"][model] = {"auroc_L_field": stats.auroc(lfield, y), "auroc_D4_T07": stats.auroc(d4, y),
                                      "decomposition_D4": decomposition(lfield, d4, y)}
        d10 = {}
        for arm, a in ARMS.items():
            rows = {i: [ok[(arm, model, i, s)] for s in a["seeds"]] for i in (sub if a["subset"] else ids)}
            result["stops_at_length"][f"{model} | {arm}"] = sum(r["done_reason"] == "length"
                                                                for v in rows.values() for r in v)
            result["seconds"][f"{model} | {arm}"] = sum(r["seconds"] for v in rows.values() for r in v)
            if a["subset"]:
                keep = np.array([i in set(sub) for i in ids])
                idx = [ids.index(i) for i in sub]
                samples = [orig[j] + [record(r["text"], i) for r in rows[i]] for j, i in zip(idx, sub, strict=True)]
                result["cells"][f"{model} | {arm}"] = cell(lfield[keep], y[keep], [greedy[j] for j in idx], samples,
                                                           d4[keep])
            else:
                samples = [[record(r["text"], i) for r in rows[i]] for i in ids]
                result["cells"][f"{model} | {arm}"] = cell(lfield, y, greedy, samples, d4)
                d10[arm] = as_array(disagreement(g, s) for g, s in zip(greedy, samples, strict=True))
        result["arms"][model] = {"D10_untruncated_minus_D10_default": ra.paired_difference(
            d10["untruncated"], d10["default"], y)}
    outcomes = [result["cells"][f"{m} | {a}"]["outcome"] for m in rep.PRIMARY for a in PRIMARY_ARMS]
    better = outcomes.count("L-field better")
    result["primary_outcomes"] = outcomes
    result["verdict"] = ("incomplete" if "incomplete" in outcomes
                         else "does not hold" if "D better" in outcomes or better <= 1
                         else "holds" if better == 4 else "partly holds")
    ANALYSIS.write_text(ra.dumps(result))
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m xreview.sampling_check")
    p.add_argument("cmd", choices=("freeze", "run", "analyze"))
    a = p.parse_args(argv)
    if a.cmd == "freeze":
        write_freeze()
        print(FREEZE.read_text(), end="")
        return 0
    if a.cmd == "run":
        return run()
    print(json.dumps({"verdict": analyze()["verdict"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
