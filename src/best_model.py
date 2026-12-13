"""Load the trained early-skip artifact and score ready-to-use video features."""
import argparse
import json
import math
import sys
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa

from modeling import SMOOTH_COLUMNS, arrays, score_vector, smooth

INTEGER = {"duration_ms", "tab", "hour_utc8", "prev_gap_ms", "session_prior_events",
           "upload_age_days", "user_past_n", "session_past_n"}
REQUIRED = {"duration_ms", "tab", "hour_utc8", "session_prior_events",
            "user_past_n", "session_past_n"}
CATEGORY = {"video_type", "first_tag"}
RATES = {"prev_skip_rate", "recent5_skip_rate", "user_past_skip_rate", "session_past_skip_rate"}


def input_columns(model):
    return tuple(c for c in model["columns"] if c not in SMOOTH_COLUMNS)


def load_model(path):
    """Load a trusted joblib file from the same project and compatible environment."""
    model = joblib.load(path)
    if model.get("target") != "early_skip" or not 0 <= model["threshold"] <= 1:
        raise ValueError("Not a supported early-skip model artifact")
    return model


def validate_feature(name, value):
    if value is None and name not in REQUIRED:
        return None
    if name in CATEGORY:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string or null")
        return value
    if name in INTEGER:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        if value < 0 or value >= (1 << 63):
            raise ValueError(f"{name} is outside the nonnegative signed 64-bit range")
        if name == "duration_ms" and value == 0:
            raise ValueError("duration_ms must be positive")
        if name == "hour_utc8" and value > 23:
            raise ValueError("hour_utc8 must be between 0 and 23")
        if name == "tab" and value > 31:
            raise ValueError("tab must be between 0 and 31")
        return value
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    if name in RATES and value > 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return float(value)


def validate_record(model, row):
    columns = input_columns(model)
    if not isinstance(row, dict):
        raise ValueError("Each record must be an object")
    extra = set(row) - set(columns)
    if extra:
        raise ValueError(f"Unexpected fields: {', '.join(sorted(extra))}")
    values = {name: validate_feature(name, row.get(name)) for name in columns}
    for prefix in ("user", "session"):
        count, rate = f"{prefix}_past_n", f"{prefix}_past_skip_rate"
        if count in values and (values[count] == 0) != (values[rate] is None):
            raise ValueError(f"{count} and {rate} disagree about missing history")
    if "user_past_n" in values and values["session_past_n"] > values["user_past_n"]:
        raise ValueError("Session history cannot exceed user history")
    return values


def predict_table(model, data):
    data = data.select(input_columns(model)).combine_chunks()
    if model["group"] == "B7":
        data = smooth(data, model["prior"])
    x = arrays(data, model["columns"])
    scores = {}
    if model["mlp_encoder"] is not None:
        neural_x = model["mlp_encoder"].transform(x).astype(np.float32)
    for name, fitted in model["bank"].items():
        scores[name] = fitted.predict_proba(neural_x if name.startswith("MLP") else x)[:, 1]
    return score_vector(model["method"], scores, model["stacker"])


def decision(score, cutoff):
    return bool(score >= cutoff)


def predict_records(model, records):
    """Return an uncalibrated score and an inclusive cutoff decision for each record."""
    rows = [validate_record(model, row) for row in records]
    if not rows:
        raise ValueError("Provide one or more feature records")
    schema = pa.schema([pa.field(c, pa.string() if c in CATEGORY else
                                pa.int64() if c in INTEGER else pa.float32())
                        for c in input_columns(model)])
    scores = predict_table(model, pa.Table.from_pylist(rows, schema=schema))
    cutoff = model["threshold"]
    return [{"score": float(score), "early_skip": decision(score, cutoff),
             "threshold": cutoff} for score in scores]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "best_model.joblib")
    parser.add_argument("--input", type=Path, required=True, help="JSON object or array of feature records")
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text())
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            raise ValueError("Input must be an object or array")
        print(json.dumps(predict_records(load_model(args.model), payload), allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as err:
        print(f"Prediction error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
