"""Train and compare prior early-skip recipes using only standard recommendation features."""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "4"

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix

from preprocess import DAY_MS, TEST_START, VAL_START, ZONE, ZONE_MS
from modeling import (
    BOOST, CV_GROUPS, FOLDS, GROUPS, METHODS, SEARCH_GROUPS, SEED, arrays,
    evaluate, fit_bank, fit_stacker, modeling_pipeline, proportional_sample,
    score_vector, smooth, timestamp, tune_threshold,
)

BASELINE = ("HGB", "B5")
REFERENCE_TEST_ROWS = 896_857


def save(output, name, value):
    target = output / name
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(target)


def table(feature_dir, name):
    data = pq.read_table(feature_dir / f"{name}.parquet").combine_chunks()
    if pc.any(data["is_rand"]).as_py():
        raise ValueError("The feature input includes events outside the standard cohort")
    return data


def vector(data, name):
    return data[name].chunk(0).to_numpy(zero_copy_only=False)


def metrics(y, scores, threshold):
    result = evaluate(y, scores, threshold)
    n = len(y)
    k = max(1, n // 10)
    order = np.argpartition(scores, -k)[-k:]
    top = int(y[order].sum())
    result.update(rows=n, positives=int(y.sum()), positive_rate=float(y.mean()),
                  constant_ap=float(y.mean()), threshold=threshold, top_decile_rows=k,
                  top_decile_positives=top, top_decile_precision=top/k,
                  top_decile_recall=top/int(y.sum()),
                  confusion_tn_fp_fn_tp=confusion_matrix(y, scores >= threshold,
                                                          labels=[False, True]).ravel().tolist())
    return result


def initial_check(train, val):
    # Preserve the initial 500k-sample AP comparison and its fixed estimators.
    eligible = np.flatnonzero(vector(train, 'label_ready_ms') < VAL_START)
    idx = np.sort(np.random.default_rng(SEED).choice(eligible, 500_000, replace=False))
    sample = train.take(idx).combine_chunks()
    y = vector(sample, "early_skip")
    y_val = vector(val, "early_skip")
    records = []
    group = "B5"
    for model, features in [(BOOST, g) for g in GROUPS] + [
            ("LogisticRegression", group), ("RandomForest", group)]:
        cols = GROUPS[features]
        start = perf_counter()
        fitted = modeling_pipeline(model, cols).fit(arrays(sample, cols), y)
        score = fitted.predict_proba(arrays(val, cols))[:, 1]
        record = {"model": model, "group": features,
                  "ap": float(average_precision_score(y_val, score)),
                  "seconds": perf_counter()-start}
        records.append(record)
    return {"train": len(sample), "eligible_after_completion_cutoff": len(eligible),
            "validation": len(val), "baseline_ap": float(y_val.mean()),
            "records": records, "test_opened": False}


def make_windows(dev, times, ready, labels, strata, spec, number, evaluation=None):
    cal_start, eval_start, end = map(timestamp, spec)
    cut = (cal_start + eval_start) // 2
    train = np.flatnonzero((times < cal_start) & (ready < cal_start))
    sampled = proportional_sample(train, strata, 300_000, SEED + number)
    stack = np.flatnonzero((times >= cal_start) & (times < cut) & (ready < cut))
    cal = np.flatnonzero((times >= cut) & (times < eval_start) & (ready < eval_start))
    prior = float(labels[train].mean())
    views = [smooth(dev.take(idx).combine_chunks(), prior) for idx in (sampled, stack, cal)]
    ys = [labels[idx] for idx in (sampled, stack, cal)]
    if evaluation is None:
        ev = np.flatnonzero((times >= eval_start) & (times < end))
        evaluation = dev.take(ev).combine_chunks()
    assert times[sampled].max() < times[stack].min() <= times[cal].min()
    assert ready[sampled].max() < cal_start and ready[stack].max() < cut and ready[cal].max() < eval_start
    eval_times = vector(evaluation, "time_ms")
    assert eval_times.min() >= eval_start and eval_times.max() < end
    views.append(smooth(evaluation, prior))
    ys.append(vector(evaluation, "early_skip"))
    info = {"fold": number, "dates_cal_day_eval_start_end": spec, "train_eligible": len(train),
            "train_sample": len(sampled), "stack_morning": len(stack), "threshold_afternoon": len(cal),
            "evaluation": len(evaluation), "training_prior": prior,
            "train_excluded_late_label": int(np.count_nonzero((times < cal_start) & (ready >= cal_start))),
            "stack_excluded_late_label": int(np.count_nonzero((times >= cal_start) & (times < cut) & (ready >= cut))),
            "threshold_excluded_late_label": int(np.count_nonzero((times >= cut) & (times < eval_start) & (ready >= eval_start)))}
    return views, ys, info


def assess(group, methods, frames, ys, fold, export_method=None, export_path=None, prior=None):
    cols = CV_GROUPS[group]
    needed = {base for method in methods for base in METHODS[method]}
    models, encoder, scores, training = fit_bank(cols, frames, ys[0], needed)
    records = []
    for method in methods:
        stacker = fit_stacker({n: v[0] for n, v in scores.items()}, ys[1]) if method == "Stack" else None
        cal = score_vector(method, {n: v[1] for n, v in scores.items()}, stacker)
        ev = score_vector(method, {n: v[2] for n, v in scores.items()}, stacker)
        threshold, adjusted = tune_threshold(ys[2], cal)
        record = {"method": method, "group": group, "threshold_macro_f1": adjusted,
                  **metrics(ys[3], ev, threshold)}
        if stacker is not None:
            record["stack_coefficients_hgb_rf_lr_deep"] = stacker.coef_[0].tolist()
            record["stack_intercept"] = float(stacker.intercept_[0])
        if method == export_method:
            bank = {name: models[name] for name in METHODS[method]}
            artifact = {"method": method, "group": group, "columns": cols,
                        "threshold": threshold, "prior": prior, "bank": bank,
                        "mlp_encoder": encoder if any(n.startswith("MLP") for n in bank) else None,
                        "stacker": stacker, "sklearn": sklearn.__version__, "target": "early_skip"}
            joblib.dump(artifact, export_path, compress=3)
            from best_model import predict_table, load_model
            # Pass unsmoothed inputs, as the application prepares B7 with the saved prior.
            reload_input = frames[3].select([c for c in frames[3].column_names
                                             if c not in ("user_skip_smoothed", "session_skip_smoothed")]).slice(0, 512)
            restored = predict_table(load_model(export_path), reload_input)
            np.testing.assert_allclose(restored, ev[:len(restored)], rtol=1e-6, atol=1e-7)
            assert np.array_equal(restored >= threshold, ev[:len(restored)] >= threshold)
            record["reload_check"] = {"rows": len(restored), "max_difference": float(np.max(np.abs(restored-ev[:len(restored)]))),
                                      "identical_decisions": True}
        records.append(record)
    print(f"Fold {fold} {group}: {', '.join(methods)}", flush=True)
    return records, training


def average(records):
    result = {}
    for row in records:
        result.setdefault((row["method"], row["group"]), []).append(row)
    return [{"method": method, "group": group, "folds": len(xs),
             "macro_f1": float(np.mean([x["macro_f1"] for x in xs])),
             "ap": float(np.mean([x["ap"] for x in xs]))}
            for (method, group), xs in result.items()]


def run(feature_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    train, val = [table(feature_dir, name) for name in ("train", "validation")]
    assert vector(train, "time_ms").max() < VAL_START <= vector(val, "time_ms").min()
    save(output, "initial_validation.json", initial_check(train, val))
    print("Initial B0–B5 AP comparison saved.", flush=True)
    dev = pa.concat_tables((train, val)).combine_chunks()
    del train, val
    times, ready, labels = [vector(dev, name) for name in ("time_ms", "label_ready_ms", "early_skip")]
    assert times.max() < TEST_START
    assert np.all(ready > times)
    tab = vector(dev, "tab")
    assert np.all((tab >= 0) & (tab < 32))
    days = (times + ZONE_MS) // DAY_MS
    strata = ((days-days.min()) * 32 + tab) * 2 + labels
    stats, fits, folds = [], {}, []
    for i, spec in enumerate(FOLDS, 1):
        views, ys, info = make_windows(dev, times, ready, labels, strata, spec, i)
        folds.append(info)
        fits[str(i)] = {}
        for group in CV_GROUPS:
            methods = tuple(METHODS) if group in SEARCH_GROUPS else ("HGB",)
            observed, training = assess(group, methods, views, ys, i)
            stats.extend(dict(fold=i, **row) for row in observed)
            fits[str(i)][group] = training
        save(output, "development.json", {"folds": folds, "records": stats, "fit_history": fits})
    averages = average(stats)

    def rank(row):
        return row["macro_f1"], row["ap"]
    eligible = [row for row in averages if row["group"] in SEARCH_GROUPS]
    winners = {method: max((row for row in eligible if row["method"] == method), key=rank)
               for method in METHODS}
    selected = max(winners.values(), key=rank)
    chosen = selected["method"], selected["group"]
    recipes = {(row["method"], row["group"]) for row in winners.values()} | {BASELINE}
    lock = {"criterion": "mean development Macro F1, tie breaker mean AP",
            "selected": selected, "candidate_groups": list(SEARCH_GROUPS), "per_method": winners,
            "fixed_comparators": sorted(recipes), "test_opened": False}
    save(output, "selection_before_test.json", lock)
    print(f"Selection locked before test: {chosen}", flush=True)
    test = table(feature_dir, "test")
    assert len(test) == REFERENCE_TEST_ROWS and int(vector(test, "early_skip").sum()) == 335_925
    views, ys, info = make_windows(dev, times, ready, labels, strata,
                                  ("2022-05-05", "2022-05-06", "2022-05-09"), 4, test)
    prior = info["training_prior"]
    const_threshold, _ = tune_threshold(ys[2], np.full(len(ys[2]), prior))
    constant = metrics(ys[3], np.full(len(ys[3]), prior), const_threshold)
    for key in ("top_decile_rows", "top_decile_positives", "top_decile_precision", "top_decile_recall"):
        constant.pop(key)
    final = []
    for group in CV_GROUPS:
        methods = tuple(method for method in METHODS if (method, group) in recipes)
        if not methods:
            continue
        export = chosen[0] if chosen[1] == group else None
        observed, _ = assess(group, methods, views, ys, "test", export, output / "best_model.joblib", prior)
        final.extend(observed)
    save(output, "test_results.json", {"window": info, "baseline": constant, "results": final,
        "daily_test_prevalence": {datetime.fromtimestamp(int(ts) / 1000, tz=ZONE).date().isoformat():
             float(ys[3][((vector(test, "time_ms") + ZONE_MS)//DAY_MS) == ((ts+ZONE_MS)//DAY_MS)].mean())
             for ts in (timestamp("2022-05-06"), timestamp("2022-05-07"), timestamp("2022-05-08"))},
        "seconds": perf_counter()-start, "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pyarrow": pa.__version__, "python": sys.version.split()[0]})
    print("Test results and verified model saved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.features, args.output)
