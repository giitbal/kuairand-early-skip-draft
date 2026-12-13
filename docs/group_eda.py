#!/usr/bin/env python3
"""학습 구간에서 스킵과 비스킵이 어떻게 다른지 집단별로 센다(결과서 밖 보충, 12/13).

입력은 src/preprocess.py가 원본에서 만든 피처 표의 train.parquet 하나다(UTC+8 2022-05-03 0시 이전).
검증·테스트 구간은 읽지 않는다. 결과는 docs/group_eda.json(숫자)과 docs/group_eda.png(그림)이고,
docs/추가분석.md 6절의 표는 extra_analysis.py가 이 JSON으로 만든다.
필요한 패키지: pyarrow, numpy, matplotlib(그림). 묶음 requirements(src/requirements.txt)에 모두 있다.

    python src/preprocess.py --data /path/to/KuaiRand-1K/data --output work/features   # src/에서 실행
    python docs/group_eda.py --features work/features
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "group_eda.json"
OUT_PNG = HERE / "group_eda.png"
SEC = 1000

# 영상 길이 구간의 경계는 KuaiRand 공식 시청 신호의 기준(유효 재생 7초, 오래 보기 18초)과 1분·3분이다.
DURATION = [("7초 이하", 0, 7 * SEC), ("7초 초과 ~ 18초", 7 * SEC, 18 * SEC), ("18초 초과 ~ 30초", 18 * SEC, 30 * SEC),
            ("30초 초과 ~ 1분", 30 * SEC, 60 * SEC), ("1분 초과 ~ 3분", 60 * SEC, 180 * SEC),
            ("3분 초과", 180 * SEC, np.inf)]
HOUR = [("0~5시", 0, 6), ("6~11시", 6, 12), ("12~17시", 12, 18), ("18~23시", 18, 24)]
RATE = [("0 이상 0.2 미만", 0, .2), ("0.2 이상 0.4 미만", .2, .4), ("0.4 이상 0.6 미만", .4, .6),
        ("0.6 이상 0.8 미만", .6, .8), ("0.8 이상 1 이하", .8, 1.0000001)]
AGE = [("0~1일", 0, 2), ("2~7일", 2, 8), ("8~30일", 8, 31), ("31~365일", 31, 366), ("366일 이상", 366, np.inf)]
TAB_SHARE = 0.01        # 행 비율이 1% 이상인 화면 코드만 따로 보이고, 나머지는 "그 밖"으로 묶는다
MEDIANS = [("duration_ms", "영상 길이(ms)"), ("prev_mean_play_ms", "직전 묶음 평균 재생시간(ms)"),
           ("prev_gap_ms", "이전 기록과의 간격(ms)"), ("recent5_skip_rate", "최근 5개 유효 영상 스킵률"),
           ("user_past_skip_rate", "사용자 과거 스킵률"), ("session_prior_events", "현재 세션의 앞선 로그 수"),
           ("upload_age_days", "업로드 경과일")]


def col(table, name):
    return table[name].combine_chunks().to_numpy(zero_copy_only=False)


def num(table, name):
    """결측은 NaN으로 바꾼 float 배열."""
    arr = table[name].combine_chunks()
    return np.where(arr.is_null().to_numpy(zero_copy_only=False), np.nan,
                    arr.fill_null(0).to_numpy(zero_copy_only=False).astype(float))


def row(label, mask, y):
    return {"label": label, "rows": int(mask.sum()), "skips": int(y[mask].sum())}


def ranges(values, bins, y, missing=None):
    out = [row(label, (values >= lo) & (values < hi), y) for label, lo, hi in bins]
    if missing is not None:
        out.append(row(missing, np.isnan(values), y))
    return [r for r in out if r["rows"]]


def build(feature_dir):
    t = pq.read_table(Path(feature_dir) / "train.parquet")
    y = col(t, "early_skip").astype(bool)
    n = len(y)
    groups = {}
    groups["duration"] = ranges(num(t, "duration_ms"), [(a, b + 1, c + 1) for a, b, c in DURATION], y)
    tab = col(t, "tab")
    codes, counts = np.unique(tab, return_counts=True)
    big = [int(c) for c, k in sorted(zip(codes, counts), key=lambda x: -x[1]) if k / n >= TAB_SHARE]
    groups["tab"] = [row(f"tab={c}", tab == c, y) for c in big]
    rest = ~np.isin(tab, big)
    groups["tab"].append(row(f"그 밖({len(codes) - len(big)}개 코드)", rest, y))
    hour = col(t, "hour_utc8")
    groups["hour"] = [row(label, (hour >= lo) & (hour < hi), y) for label, lo, hi in HOUR]
    groups["hour24"] = [row(str(h), hour == h, y) for h in range(24)]
    groups["user_past_skip_rate"] = ranges(num(t, "user_past_skip_rate"), RATE, y, "이력 없음")
    prev = num(t, "prev_skip_rate")
    groups["prev_skip_rate"] = [row("모두 스킵(1)", prev == 1, y), row("일부 스킵(0과 1 사이)", (prev > 0) & (prev < 1), y),
                                row("스킵 없음(0)", prev == 0, y), row("알 수 없음(결측)", np.isnan(prev), y)]
    vtype = np.array([v if v is not None else "없음" for v in t["video_type"].to_pylist()])
    groups["video_type"] = [row(v, vtype == v, y) for v in ("NORMAL", "AD", "UNKNOWN", "없음") if (vtype == v).any()]
    groups["upload_age"] = ranges(num(t, "upload_age_days"), AGE, y, "없음")
    for key, rows in groups.items():
        if key != "hour24" and key != "prev_skip_rate":
            assert sum(r["rows"] for r in rows) == n, key
    assert sum(r["rows"] for r in groups["prev_skip_rate"]) == n
    medians = []
    for name, label in MEDIANS:
        v = num(t, name)
        ok = ~np.isnan(v)
        # float32 열의 꼬리(0.2750000059…)를 없애려고 소수 넷째 자리에서 반올림한다
        medians.append({"name": name, "label": label, "skip": round(float(np.median(v[ok & y])), 4),
                        "keep": round(float(np.median(v[ok & ~y])), 4), "missing": int((~ok).sum())})
    times = col(t, "time_ms")
    return {"source": "src/preprocess.py 출력 train.parquet (UTC+8 2022-05-03 0시 이전, 검증·테스트 구간 제외)",
            "rows": n, "skips": int(y.sum()), "first_time_ms": int(times.min()), "last_time_ms": int(times.max()),
            "groups": groups, "medians": medians}


def figure(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    overall = 100 * result["skips"] / result["rows"]
    panels = [("영상 길이 구간", "duration"), ("화면 코드(tab)", "tab"), ("시간대(UTC+8, 시)", "hour24"),
              ("사용자 과거 스킵률", "user_past_skip_rate")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=110)
    short = {"duration": ["7초 이하", "7~18초", "18~30초", "30초~1분", "1~3분", "3분 초과"],
             "user_past_skip_rate": ["0~0.2", "0.2~0.4", "0.4~0.6", "0.6~0.8", "0.8~1", "이력 없음"]}
    for ax, (title, key) in zip(axes.flat, panels):
        rows = result["groups"][key]
        labels = short.get(key, [r["label"] for r in rows])[:len(rows)]
        rates = [100 * r["skips"] / r["rows"] for r in rows]
        ax.bar(range(len(rows)), rates, color="#4C78A8")
        ax.axhline(overall, color="#E45756", ls="--", lw=1.2, label=f"학습 구간 전체 {overall:.2f}%")
        ax.set_xticks(range(len(rows)), labels, fontsize=8 if key != "hour24" else 7)
        ax.set_ylim(0, 100)
        ax.set_ylabel("스킵률(%)")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8, loc="upper left")
        if key != "hour24":
            for i, r in enumerate(rows):
                share = 100 * r["rows"] / result["rows"]
                note = f"{share:.1f}%" if share >= 0.05 else f"{r['rows']:,}건"
                ax.text(i, rates[i] + 1.5, note, ha="center", fontsize=7, color="#555555")
    fig.suptitle(f"학습 구간 {result['rows']:,}건의 집단별 조기 스킵률 (막대 위 숫자: 행 비율)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", required=True, type=Path, help="src/preprocess.py의 --output 폴더")
    parser.add_argument("--no-figure", action="store_true", help="그림을 만들지 않는다")
    args = parser.parse_args()
    result = build(args.features)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if not args.no_figure:
        figure(result)
    print(f"{OUT_JSON.name}: {result['rows']:,}행, 스킵 {result['skips']:,}건")
