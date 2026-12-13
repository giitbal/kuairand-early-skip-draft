"""Verify point-in-time features and run reproducible inference and edge-case checks."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from best_model import decision, input_columns, load_model, predict_records
from modeling import smooth


def audit_features(directory):
    fields = ["user_id", "time_ms", "is_rand", "early_skip", "duration_ms", "label_ready_ms",
              "prev_mean_play_ms", "prev_skip_rate", "prev_gap_ms", "recent5_skip_rate",
              "session_prior_events", "user_past_skip_rate", "session_past_skip_rate",
              "user_past_n", "session_past_n"]
    history = fields[6:]
    total = {}
    for split in ("train", "validation", "test"):
        table = pq.read_table(directory / f"{split}.parquet", columns=fields).combine_chunks()
        values = {key: table[key].chunk(0).to_numpy(zero_copy_only=False) for key in fields}
        if split == "test":
            assert (len(table), int(values["early_skip"].sum())) == (896_857, 335_925)
        assert not values["is_rand"].any()
        assert np.all(values["duration_ms"] > 0)
        assert np.all(values["label_ready_ms"] > values["time_ms"])
        for prefix in ("user", "session"):
            assert np.array_equal(values[f"{prefix}_past_n"] == 0,
                                  np.isnan(values[f"{prefix}_past_skip_rate"]))
        ties = ((values["user_id"][1:] == values["user_id"][:-1]) &
                (values["time_ms"][1:] == values["time_ms"][:-1]))
        for key in history:
            left, right = values[key][1:][ties], values[key][:-1][ties]
            assert np.array_equal(left, right, equal_nan=True), (key, split)
        total[split] = {"rows": len(table), "same_user_time_neighbor_pairs_checked": int(ties.sum()),
                        "outside_standard": 0, "inconsistent_history_counts": 0}
    return total


def check(model_path, feature_dir=None):
    model = load_model(model_path)
    default = {
        "duration_ms": 12_000, "tab": 1, "hour_utc8": 18,
        "prev_mean_play_ms": 5200, "prev_skip_rate": 0.5, "prev_gap_ms": 6800,
        "recent5_skip_rate": 0.6, "session_prior_events": 5,
        "video_type": "NORMAL", "first_tag": "6", "upload_age_days": 10,
        "user_past_skip_rate": .4, "session_past_skip_rate": .5,
        "user_past_n": 20, "session_past_n": 4,
    }
    columns = input_columns(model)
    normal = {name: default[name] for name in columns}
    no_history = {**normal}
    for key in ("prev_mean_play_ms", "prev_skip_rate", "prev_gap_ms", "recent5_skip_rate",
                "video_type", "first_tag", "upload_age_days", "user_past_skip_rate", "session_past_skip_rate"):
        if key in no_history:
            no_history[key] = None
    for key in ("session_prior_events", "user_past_n", "session_past_n"):
        if key in no_history:
            no_history[key] = 0
    inputs = [normal, no_history, {**normal, "first_tag": "never_seen_category_2026"}]
    assert "first_tag" in columns
    output = predict_records(model, inputs)
    assert all(0 <= p["score"] <= 1 and p["early_skip"] == (p["score"] >= p["threshold"]) for p in output)

    cutoff = model["threshold"]
    scores = [float(np.nextafter(cutoff, -np.inf)), cutoff, float(np.nextafter(cutoff, np.inf))]
    boundary = [decision(score, cutoff) for score in scores]
    assert boundary == [False, True, True]
    bad_cases = {
        "zero_duration": [{**normal, "duration_ms": 0}],
        "missing_duration": [{k: v for k,v in normal.items() if k != "duration_ms"}],
        "invalid_hour": [{**normal, "hour_utc8": 24}],
        "invalid_rate": [{**normal, "recent5_skip_rate": 1.1}],
        "unexpected_label": [{**normal, "early_skip": True}],
        "nonfinite": [{**normal, "prev_mean_play_ms": float("inf")}],
        "empty_batch": [],
    }
    if "session_past_n" in normal:
        bad_cases["inconsistent_rate_count"] = [{**normal, "session_past_n": 0}]
    reasons = {}
    for name, payload in bad_cases.items():
        try:
            predict_records(model, payload)
        except ValueError as error:
            reasons[name] = str(error)
        else:
            raise AssertionError(f"Invalid input accepted: {name}")
    if model["group"] == "B7":
        import pyarrow as pa
        table = pa.table({"user_past_skip_rate": [None, .4], "session_past_skip_rate": [None, .5],
                          "user_past_n": [0, 20], "session_past_n": [0, 4]})
        transformed = smooth(table, model["prior"])
        for name in ("user_skip_smoothed", "session_skip_smoothed"):
            assert np.isclose(transformed[name][0].as_py(), model["prior"])
    with tempfile.TemporaryDirectory() as temp:
        valid_path = Path(temp) / "valid.json"
        invalid_path = Path(temp) / "invalid.json"
        valid_path.write_text(json.dumps(inputs))
        invalid_path.write_text(json.dumps(bad_cases["zero_duration"]))
        cli = [sys.executable, "-B", str(Path(__file__).with_name("best_model.py")),
               "--model", str(model_path), "--input"]
        valid = subprocess.run(cli+[str(valid_path)], capture_output=True, text=True, check=True)
        cli_output = json.loads(valid.stdout)
        cli_delta = max(abs(a["score"] - b["score"]) for a, b in zip(output, cli_output, strict=True))
        assert cli_delta <= 1e-12, cli_delta
        assert [(r["early_skip"], r["threshold"]) for r in cli_output] == [
            (r["early_skip"], r["threshold"]) for r in output]
        invalid = subprocess.run(cli+[str(invalid_path)], capture_output=True, text=True)
        assert invalid.returncode == 2 and "duration_ms must be positive" in invalid.stderr
    checks = {"method": model["method"], "group": model["group"],
              "sample_inputs": inputs, "sample_outputs": output,
              "threshold_boundary": {"scores": scores, "expected": [False, True, True], "actual": boundary},
              "rejected_cases": reasons, "cli_valid_returncode": valid.returncode,
              "cli_invalid_returncode": invalid.returncode,
              "cli_score_max_difference": cli_delta}
    if feature_dir is not None:
        checks["feature_integrity"] = audit_features(feature_dir)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.model, args.features)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
