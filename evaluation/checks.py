"""Data and prediction checks run before any metric is computed.

Each check returns (name, passed, detail). `run_all` raises if any fails, so a
broken input never produces a metric table.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BPS = 10_000.0
PRED_COLUMNS = ["feature_date", "target_date", "split", "model", "feature_set",
                "y_true", "y_pred"]


def load_protocol():
    return json.loads((DATA / "protocol.json").read_text())


def load_features(name):
    return pd.read_csv(DATA / f"features_{name}.csv",
                       parse_dates=["feature_date", "target_date"])


# ---------- feature files (Part A's handoff) ----------

def check_feature_files(protocol):
    results = []
    frames = {k: load_features(k) for k in protocol["feature_sets"]}
    base = frames["7"]

    # same samples and labels across the three files
    same = all(
        f[["feature_date", "target_date", "split"]].equals(base[["feature_date", "target_date", "split"]])
        and np.allclose(f["target_bps"], base["target_bps"])
        for f in frames.values()
    )
    results.append(("same samples and labels in all feature sets", same, f"{len(base)} rows"))

    # columns match protocol
    for k, cols in protocol["feature_sets"].items():
        missing = [c for c in cols if c not in frames[k].columns]
        results.append((f"features_{k}.csv has protocol columns", not missing,
                        f"missing {missing}" if missing else f"{len(cols)} columns"))

    # split counts
    counts = base["split"].value_counts().to_dict()
    results.append(("split counts match protocol", counts == protocol["counts"], str(counts)))

    # split boundaries: both dates inside the split window
    bad = 0
    for split, (start, end) in protocol["splits"].items():
        s = base[base["split"] == split]
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        bad += int(((s["feature_date"] < lo) | (s["target_date"] >= hi)).sum())
    results.append(("feature and target dates inside their split", bad == 0, f"{bad} violations"))

    # target is strictly after feature date and dates are sorted
    order_ok = bool((base["target_date"] > base["feature_date"]).all()
                    and base["feature_date"].is_monotonic_increasing)
    results.append(("target_date after feature_date, rows sorted", order_ok, ""))

    # label alignment: next row's same-day range equals this row's target
    nxt = base.shift(-1)
    linked = base["target_date"] == nxt["feature_date"]
    diff = (nxt.loc[linked, "range_1"] * BPS - base.loc[linked, "target_bps"]).abs()
    results.append(("target_bps equals next session's range_1",
                    bool((diff < 1e-6).all()),
                    f"{int(linked.sum())} linked rows, max diff {diff.max():.2e} bps"))

    results.append(("target_bps finite and non-negative",
                    bool(np.isfinite(base["target_bps"]).all() and (base["target_bps"] >= 0).all()), ""))
    return results


# ---------- prediction files (Part B's handoff, or placeholders) ----------

def check_predictions(preds, features):
    results = []
    missing = [c for c in PRED_COLUMNS if c not in preds.columns]
    results.append(("prediction columns present", not missing, f"missing {missing}" if missing else ""))
    if missing:
        return results

    dup = preds.duplicated(["target_date", "split", "model", "feature_set"]).sum()
    results.append(("one prediction per date, model and feature set", dup == 0, f"{dup} duplicates"))

    finite = np.isfinite(preds["y_pred"]).all() and np.isfinite(preds["y_true"]).all()
    results.append(("predictions finite", bool(finite), ""))

    truth = features.set_index("target_date")["target_bps"]
    joined = preds["target_date"].map(truth)
    unknown = int(joined.isna().sum())
    results.append(("every target_date exists in the feature files", unknown == 0, f"{unknown} unknown"))
    if unknown == 0:
        err = (joined - preds["y_true"]).abs().max()
        results.append(("y_true equals target_bps", bool(err < 1e-6), f"max diff {err:.2e}"))

    split_of = features.set_index("target_date")["split"]
    wrong_split = int((preds["target_date"].map(split_of) != preds["split"]).sum())
    results.append(("split labels match the feature files", wrong_split == 0, f"{wrong_split} mismatched"))
    return results


def run_all(preds=None, verbose=True):
    protocol = load_protocol()
    results = check_feature_files(protocol)
    if preds is not None:
        results += check_predictions(preds, load_features("7"))
    if verbose:
        for name, ok, detail in results:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = [r for r in results if not r[1]]
    if failed:
        raise SystemExit(f"{len(failed)} check(s) failed")
    return results


if __name__ == "__main__":
    run_all()
