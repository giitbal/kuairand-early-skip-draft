"""Generate audited KuaiRand-1K skip features from standard recommendation logs only."""
import argparse
import csv
import heapq
import json
from bisect import insort
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
FILES = {
    "warmup": "log_standard_4_08_to_4_21_1k.csv",
    "standard": "log_standard_4_22_to_5_08_1k.csv",
}
ZONE = timezone(timedelta(hours=8))
DAY_MS = 86_400_000
ZONE_MS = 8 * 3_600_000
SESSION_MS = 10 * 60_000
SPLITS = ("train", "validation", "test")
VAL_START = int(datetime(2022, 5, 3, tzinfo=ZONE).timestamp() * 1000)
TEST_START = int(datetime(2022, 5, 6, tzinfo=ZONE).timestamp() * 1000)
SOURCE_FIELDS = (
    "user_id", "video_id", "time_ms", "duration_ms", "tab", "play_time_ms", "is_rand",
)
BASE = ("duration_ms", "tab", "hour_utc8")
PREVIOUS = ("prev_mean_play_ms", "prev_skip_rate", "prev_gap_ms")
RECENT = ("recent5_skip_rate", "session_prior_events")
META = ("video_type", "first_tag", "upload_age_days")
AGG = ("user_past_skip_rate", "session_past_skip_rate")
GROUPS = {
    "B0": BASE,
    "B1": BASE + PREVIOUS,
    "B2": BASE + PREVIOUS + RECENT,
    "B3": BASE + PREVIOUS + RECENT + META,
    "B4": BASE + PREVIOUS + RECENT + META + AGG[:1],
    "B5": BASE + PREVIOUS + RECENT + META + AGG,
}
BASE_SCHEMA = pa.schema([
    ("user_id", pa.int32()), ("video_id", pa.int32()), ("time_ms", pa.int64()),
    ("is_rand", pa.bool_()), ("early_skip", pa.bool_()),
    ("duration_ms", pa.int32()), ("tab", pa.int8()), ("hour_utc8", pa.int8()),
    ("prev_mean_play_ms", pa.float32()), ("prev_skip_rate", pa.float32()),
    ("prev_gap_ms", pa.int64()), ("recent5_skip_rate", pa.float32()),
    ("session_prior_events", pa.int32()),
    ("user_past_skip_rate", pa.float32()), ("session_past_skip_rate", pa.float32()),
])
SCHEMA = BASE_SCHEMA.append(pa.field("video_type", pa.string())).append(
    pa.field("first_tag", pa.string())).append(pa.field("upload_age_days", pa.int32()))

def split_at(ts):
    return "test" if ts >= TEST_START else "validation" if ts >= VAL_START else "train"

def early_skip(play, duration):
    return play < min(3000, duration)

def stream(path, source, audit, quality):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader)
        indexes = [header.index(name) for name in SOURCE_FIELDS]
        previous_key = (-1, -1)
        seen = set()
        for row in reader:
            audit[source, "raw"] += 1
            user, video, ts, duration, tab, play, flag = (
                int(row[i]) if row[i] else -1 for i in indexes
            )
            quality[source, "missing_selected_field"] += any(not row[i] for i in indexes)
            quality[source, "play_zero"] += play == 0
            quality[source, "duration_zero"] += duration == 0
            quality[source, "play_and_duration_zero"] += play == 0 and duration == 0
            quality[source, "zero_play_tab0"] += play == 0 and tab == 0
            quality[source, "negative_play_or_duration"] += min(play, duration) < 0
            quality[source, "play_greater_than_positive_duration"] += duration > 0 and play > duration
            quality[source, "eda_length_ge_5s_play_positive"] += duration >= 5000 and play > 0
            for cutoff in (2000, 3000, 5000):
                quality[source, f"eda_play_lt_{cutoff}"] += duration >= 5000 and 0 < play < cutoff
            key = user, ts
            if key < previous_key or user < 0 or ts < 0 or video < 0 or flag != 0:
                raise ValueError(f"Invalid order or key at {path}:{reader.line_num}")
            if key != previous_key:
                seen.clear()
                previous_key = key
            exact = tuple(row)
            if exact in seen:
                audit[source, "exact_duplicates"] += 1
                continue
            seen.add(exact)
            eligible = duration > 0 and play > 0
            audit[source, "eligible" if eligible else "unlabeled"] += 1
            yield key, (source, video, duration, tab, play, flag, eligible)

class History:
    def __init__(self):
        self.session_count = 0
        self.previous_ts = None
        self.previous_stats = None
        self.previous_ready = None
        self.pending = []
        self.session_start = None
        self.user_n = self.user_skips = self.session_n = self.session_skips = 0
        self.recent = []

    def before(self, ts):
        gap = ts - self.previous_ts if self.previous_ts is not None else None
        if gap is None or gap >= SESSION_MS:
            self.session_count = 0
            self.session_start = ts
            self.session_n = self.session_skips = 0
        while self.pending and self.pending[0][0] < ts:
            _, batch_ts, eligible, skipped, origin, standard_n, standard_skips = heapq.heappop(self.pending)
            self.user_n += standard_n
            self.user_skips += standard_skips
            if origin == self.session_start:
                self.session_n += standard_n
                self.session_skips += standard_skips
            insort(self.recent, (batch_ts, eligible, skipped))
            if len(self.recent) > 5:
                del self.recent[0]
        remaining = 5
        fractionally_skipped = 0.0
        for _, eligible, skipped in reversed(self.recent):
            take = min(remaining, eligible)
            fractionally_skipped += take * skipped / eligible
            remaining -= take
            if not remaining:
                break
        available = 5 - remaining
        recent_rate = fractionally_skipped / available if available else None
        previous_known = self.previous_ready is not None and self.previous_ready < ts
        mean, rate = self.previous_stats if previous_known else (None, None)
        user_rate = self.user_skips / self.user_n if self.user_n else None
        session_rate = self.session_skips / self.session_n if self.session_n else None
        return mean, rate, gap, recent_rate, self.session_count, user_rate, session_rate

    def after(self, ts, rows):
        self.previous_ts = ts
        self.session_count += len(rows)
        eligible = [(play, duration) for _, _, duration, _, play, _, valid in rows if valid]
        if not eligible:
            self.previous_ready = None
            self.previous_stats = None
            return
        count = len(eligible)
        played = sum(play for play, _ in eligible)
        skipped = sum(early_skip(play, duration) for play, duration in eligible)
        # Batch ordering is unknown. Sum of play times provides a conservative
        # completion proxy even if the valid plays were sequential.
        self.previous_ready = ts + played
        self.previous_stats = played / count, skipped / count
        heapq.heappush(self.pending, (self.previous_ready, ts, count, skipped,
                                     self.session_start, count, skipped))

class Metadata:
    def __init__(self, path):
        fields = ["video_id", "video_type", "tag", "upload_dt"]
        table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
            include_columns=fields,
            column_types={"video_id": pa.int32(), "video_type": pa.string(),
                          "tag": pa.string(), "upload_dt": pa.string()},
            strings_can_be_null=True,
        )).combine_chunks()
        self.ids = table["video_id"].chunk(0).to_numpy()
        if not np.all(self.ids[1:] > self.ids[:-1]):
            raise ValueError("Metadata video_id must be sorted and unique for a one-to-one lookup")
        self.types = table["video_type"].chunk(0)
        self.tags = pc.extract_regex(table["tag"].chunk(0), r"^\s*(?P<first>[0-9]+)").field("first")
        self.days = pc.cast(pc.cast(pc.strptime(table["upload_dt"].chunk(0), format="%Y-%m-%d",
                                              unit="s", error_is_null=True), pa.date32()), pa.int32())
        self.audit = Counter()

    def enrich(self, table):
        videos = table["video_id"].chunk(0).to_numpy()
        positions = np.minimum(np.searchsorted(self.ids, videos), len(self.ids) - 1)
        matched = self.ids[positions] == videos
        indices = pa.array(positions, mask=~matched)
        utc8_days = (table["time_ms"].chunk(0).to_numpy() + ZONE_MS) // DAY_MS
        uploaded = pc.take(self.days, indices)
        age = pc.subtract(pa.array(utc8_days, type=pa.int32()), uploaded)
        valid = pc.fill_null(pc.greater_equal(age, 0), False)
        arrays = [pc.take(self.types, indices), pc.take(self.tags, indices), age]
        fields = [pc.if_else(valid, values, pa.scalar(None, type=values.type)) for values in arrays]
        future = pc.fill_null(pc.less(age, 0), False).to_numpy(zero_copy_only=False)
        self.audit["standard", "before_join"] += len(table)
        self.audit["standard", "matched_id"] += int(matched.sum())
        self.audit["standard", "with_metadata"] += int(valid.to_numpy(zero_copy_only=False).sum())
        self.audit["standard", "future_upload"] += int(future.sum())
        self.audit["standard", "after_join"] += len(table)
        return pa.Table.from_arrays(list(table.columns) + fields, schema=SCHEMA)

def build(data, output):
    metadata = Metadata(data / "video_features_basic_1k.csv")
    audit, quality, counts, nulls = Counter(), Counter(), Counter(), Counter()
    users = {name: set() for name in SPLITS}
    dates = {name: [] for name in SPLITS}
    users_seen = set()
    schema = SCHEMA.append(pa.field("user_past_n", pa.int32())).append(
        pa.field("session_past_n", pa.int32())).append(pa.field("label_ready_ms", pa.int64()))
    base = BASE_SCHEMA.append(pa.field("user_past_n", pa.int32())).append(
        pa.field("session_past_n", pa.int32())).append(pa.field("label_ready_ms", pa.int64()))
    output.mkdir(parents=True, exist_ok=False)
    pending = {name: [] for name in SPLITS}
    events = heapq.merge(*(stream(data / name, source, audit, quality)
                           for source, name in FILES.items()), key=lambda item: item[0])

    def flush(part, writer):
        rows = pending[part]
        if not rows:
            return
        buffer = pa.Table.from_arrays(
            [pa.array(column, type=field.type) for column, field in zip(zip(*rows), base)],
            schema=base)
        joined = metadata.enrich(buffer.select(BASE_SCHEMA.names))
        assert len(joined) == len(buffer)
        full = pa.Table.from_arrays(
            list(joined.columns) + [buffer[name] for name in base.names[len(BASE_SCHEMA):]],
            schema=schema)
        for field in (*GROUPS["B5"], "user_past_n", "session_past_n"):
            nulls[part, field] += full[field].null_count
        writer.write_table(full)
        rows.clear()

    with ExitStack() as stack:
        writers = {name: stack.enter_context(
            pq.ParquetWriter(output / f"{name}.parquet", schema, compression="zstd")) for name in SPLITS}
        for user, user_stream in groupby(events, key=lambda item: item[0][0]):
            history = History()
            for (_, ts), group in groupby(user_stream, key=lambda item: item[0]):
                rows = [row for _, row in group]
                features = history.before(ts)
                u_count, s_count = history.user_n, history.session_n
                assert (u_count == 0) == (features[-2] is None)
                assert (s_count == 0) == (features[-1] is None)
                part = split_at(ts)
                local_hour = (ts + ZONE_MS) // 3_600_000 % 24
                label_ready = ts + sum(row[4] for row in rows if row[-1])
                standard_size = sum(row[0] == "standard" for row in rows)
                if standard_size:
                    users_seen.add(user)
                    if standard_size > 1:
                        quality["standard", "tied_after_dedup"] += standard_size
                    quality["standard", "timestamp_batches"] += 1
                for source, video, duration, tab, play, flag, valid in rows:
                    if source != "standard" or not valid:
                        continue
                    target = early_skip(play, duration)
                    counts[part, "rows"] += 1
                    counts[part, "skips"] += target
                    users[part].add(user)
                    if not dates[part]:
                        dates[part] = [ts, ts]
                    else:
                        dates[part] = [min(dates[part][0], ts), max(dates[part][1], ts)]
                    pending[part].append((user, video, ts, bool(flag), target, duration,
                                          tab, local_hour, *features, u_count, s_count, label_ready))
                history.after(ts, rows)
                if len(pending[part]) >= 50_000:
                    flush(part, writers[part])
        for part in SPLITS:
            flush(part, writers[part])

    assert all(audit[s, "raw"] == sum(audit[s, k] for k in ("exact_duplicates", "unlabeled", "eligible"))
               for s in FILES)
    assert sum(counts[s, "rows"] for s in SPLITS) == audit["standard", "eligible"]
    assert dates["train"][1] < VAL_START <= dates["validation"][0]
    assert dates["validation"][1] < TEST_START <= dates["test"][0]
    assert metadata.audit["standard", "before_join"] == metadata.audit["standard", "after_join"]

    def iso(ts):
        return datetime.fromtimestamp(ts / 1000, tz=ZONE).isoformat()
    result = {
        "input_files": [*FILES.values(), "video_features_basic_1k.csv"],
        "raw_scope": {s: {k: v for (source, k), v in sorted(quality.items()) if source == s}
                      for s in FILES},
        "source": {s: {k: v for (source, k), v in sorted(audit.items()) if source == s}
                   for s in FILES},
        "analysis_users": len(users_seen),
        "metadata": {k: v for (s, k), v in metadata.audit.items() if s == "standard"},
        "splits": {part: {"rows": counts[part, "rows"], "skips": counts[part, "skips"],
                         "users": len(users[part]), "utc8": [iso(t) for t in dates[part]],
                         "null_counts": {c: nulls[part, c] for c in (*GROUPS["B5"], "user_past_n", "session_past_n")}}
                   for part in SPLITS},
    }
    (output / "preprocessing_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.output)
