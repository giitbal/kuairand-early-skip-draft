"""Fixed preprocessing, classifiers and selection metrics reused from the prior phase2 experiments."""
from datetime import datetime
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from preprocess import GROUPS, ZONE

SEED = 20261208
CAT = frozenset(("tab", "hour_utc8", "video_type", "first_tag"))
LOG = frozenset(("duration_ms", "prev_mean_play_ms", "prev_gap_ms", "session_prior_events"))
RF_TREES = 64

FOLDS = (("2022-04-26", "2022-04-27", "2022-04-29"),
         ("2022-04-29", "2022-04-30", "2022-05-02"),
         ("2022-05-02", "2022-05-03", "2022-05-06"))
COUNT_COLUMNS = ("user_past_n", "session_past_n")
SMOOTH_COLUMNS = ("user_skip_smoothed", "session_skip_smoothed")
CV_GROUPS = {**GROUPS, "B6": GROUPS["B5"] + COUNT_COLUMNS,
             "B7": GROUPS["B5"] + COUNT_COLUMNS + SMOOTH_COLUMNS}
BOOST = "HistGradientBoosting"
SEARCH_GROUPS = ("B3", "B5", "B6", "B7")
METHODS = {
    "HGB": ("HGB",),
    "RF": ("RF",),
    "LR": ("LR",),
    "MLP": ("MLP_1",),
    "DeepMean": ("MLP_1", "MLP_2"),
    "TreeDeepMean": ("HGB", "MLP_1", "MLP_2"),
    "AllMean": ("HGB", "RF", "LR", "MLP_1", "MLP_2"),
    "Stack": ("HGB", "RF", "LR", "MLP_1", "MLP_2"),
}
TREE = {"HGB": BOOST, "RF": "RandomForest", "LR": "LogisticRegression"}


def arrays(data, columns):
    out = np.empty((len(data), len(columns)), dtype=object)
    for i, key in enumerate(columns):
        values = data[key].chunk(0)
        if key in CAT:
            values = pc.fill_null(pc.cast(values, "string"), "__missing__")
        out[:, i] = values.to_numpy(zero_copy_only=False)
    return out


def log1p_float(values):
    return np.log1p(np.asarray(values, dtype=np.float32))


def modeling_pipeline(name, cols):
    cat = [i for i, k in enumerate(cols) if k in CAT]
    num = [i for i, k in enumerate(cols) if k not in CAT]
    if name == "HistGradientBoosting":
        categories = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                    min_frequency=100, max_categories=64, dtype=np.float32)
        transform = ColumnTransformer([("cat", categories, cat), ("num", "passthrough", num)])
        model = HistGradientBoostingClassifier(
            categorical_features=list(range(len(cat))), max_iter=100, max_leaf_nodes=31,
            learning_rate=0.12, min_samples_leaf=60, early_stopping=False, random_state=SEED,
        )
    else:
        log = [i for i, k in enumerate(cols) if k in LOG]
        rates = [i for i in num if i not in log]
        categories = OneHotEncoder(min_frequency=100, max_categories=48,
                                   handle_unknown="infrequent_if_exist", dtype=np.float32)
        basic_numeric = [("missing", SimpleImputer(strategy="median", add_indicator=True,
                                                   keep_empty_features=True))]
        if name == "LogisticRegression":
            basic_numeric.append(("scale", StandardScaler()))
        parts = [("cat", categories, cat)]
        if log:
            parts.append(("log", Pipeline([("log1p", FunctionTransformer(log1p_float))] +
                                          basic_numeric), log))
        if rates:
            parts.append(("rates", Pipeline(basic_numeric), rates))
        transform = ColumnTransformer(parts, sparse_threshold=1.0)
        if name == "LogisticRegression":
            model = LogisticRegression(max_iter=300, random_state=SEED)
        else:
            model = RandomForestClassifier(n_estimators=RF_TREES, max_depth=15,
                                           min_samples_leaf=30, random_state=SEED, n_jobs=4)
    return Pipeline([("features", transform), ("classifier", model)])


def timestamp(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=ZONE).timestamp() * 1000)


def proportional_sample(ids, all_strata, cap, seed):
    if len(ids) <= cap:
        return ids
    strata = all_strata[ids]
    counts = np.bincount(strata)
    expected = counts * (cap / len(ids))
    quotas = expected.astype(np.int64)
    remaining = cap - quotas.sum()
    if remaining:
        quotas[np.argsort(-(expected - quotas), kind="stable")[:remaining]] += 1
    assert np.all(quotas <= counts)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(ids)), strata))
    offsets = np.cumsum(counts) - counts
    within_group = np.arange(len(ids)) - offsets[strata[order]]
    sampled = ids[order[within_group < quotas[strata[order]]]]
    observed = np.bincount(all_strata[sampled], minlength=len(quotas))
    assert len(sampled) == cap and np.array_equal(observed, quotas)
    return np.sort(sampled)


def smooth(table, prior):
    result = table
    for output, rate_column, count_column, strength in zip(
        SMOOTH_COLUMNS, ("user_past_skip_rate", "session_past_skip_rate"),
        COUNT_COLUMNS, (20, 10),
    ):
        rate = table[rate_column].chunk(0).to_numpy(zero_copy_only=False)
        count = table[count_column].chunk(0).to_numpy()
        successes = np.rint(np.nan_to_num(rate) * count)
        value = (successes + strength * prior) / (count + strength)
        result = result.append_column(output, pa.array(value.astype(np.float32)))
    return result


def tune_threshold(y, score):
    assert len(y) == len(score) and np.all(np.isfinite(score))
    # Average the two class F1 scores at every distinct candidate threshold.
    index = np.argsort(-score, kind="stable")
    scores, target = score[index], y[index]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.r_[0, np.cumsum(target, dtype=np.int64)[ends]]
    fp = np.r_[0, ends + 1] - tp
    fn = int(target.sum()) - tp
    tn = len(target) - int(target.sum()) - fp
    pos = np.divide(2*tp, 2*tp+fp+fn, out=np.zeros(len(tp)), where=(2*tp+fp+fn) > 0)
    neg = np.divide(2*tn, 2*tn+fp+fn, out=np.zeros(len(tn)), where=(2*tn+fp+fn) > 0)
    options = np.r_[np.nextafter(float(scores[0]), np.inf), scores[ends]]
    macro = (pos + neg) / 2
    tied = np.flatnonzero(macro == macro.max())
    chosen = tied[np.argmin(np.abs(options[tied] - 0.5))]
    return float(options[chosen]), float(macro[chosen])


def evaluate(y, score, threshold):
    p, r, f, _ = precision_recall_fscore_support(y, score >= threshold,
                                                  labels=[False, True], zero_division=0)
    return dict(macro_f1=float(f.mean()), ap=float(average_precision_score(y, score)),
                class_precision=p.tolist(), class_recall=r.tolist(), class_f1=f.tolist())


def fit_bank(cols, frames, y, needed):
    import warnings

    x = [arrays(frame, cols) for frame in frames]
    models, scores, training = {}, {}, {}
    encoder = None
    for name in sorted(needed & TREE.keys()):
        start = perf_counter()
        model = modeling_pipeline(TREE[name], cols).fit(x[0], y)
        models[name] = model
        scores[name] = [model.predict_proba(part)[:, 1] for part in x[1:]]
        training[name] = {"seconds": perf_counter() - start}
    neural = sorted(needed & {"MLP_1", "MLP_2"})
    if neural:
        encoder = modeling_pipeline("LogisticRegression", cols).named_steps["features"]
        x_train = encoder.fit_transform(x[0]).astype(np.float32)
        x_eval = [encoder.transform(part).astype(np.float32) for part in x[1:]]
        for name in neural:
            start = perf_counter()
            model = MLPClassifier(hidden_layer_sizes=(96, 48, 24), activation="relu",
                                  solver="adam", alpha=.0003, batch_size=1024,
                                  learning_rate_init=.001, early_stopping=False,
                                  random_state=SEED + (name == "MLP_2"), max_iter=18)
            with threadpool_limits(limits=1, user_api="blas"), warnings.catch_warnings(record=True) as events:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x_train, y)
                scores[name] = [model.predict_proba(part)[:, 1] for part in x_eval]
            models[name] = model
            training[name] = {"seconds": perf_counter() - start, "epochs": model.n_iter_,
                              "loss": [float(value) for value in model.loss_curve_],
                              "iteration_warning": any(issubclass(event.category, ConvergenceWarning)
                                                       for event in events)}
    return models, encoder, scores, training


def score_vector(method, parts, stack_model=None):
    if method in ("HGB", "RF", "LR", "MLP"):
        return parts[METHODS[method][0]]
    deep = (parts["MLP_1"] + parts["MLP_2"]) * .5
    if method == "DeepMean":
        return deep
    if method == "TreeDeepMean":
        return (parts["HGB"] + deep) * .5
    matrix = np.column_stack([parts["HGB"], parts["RF"], parts["LR"], deep])
    return matrix.mean(axis=1) if method == "AllMean" else stack_model.predict_proba(matrix)[:, 1]


def fit_stacker(parts, y):
    deep = (parts["MLP_1"] + parts["MLP_2"]) * .5
    matrix = np.column_stack([parts["HGB"], parts["RF"], parts["LR"], deep])
    return LogisticRegression(max_iter=200, random_state=SEED).fit(matrix, y)
