#!/usr/bin/env python3
"""결과서 값으로 계산한 추가 분석(docs/추가분석.md의 표)을 다시 만든다.

입력은 같은 폴더의 결과서 사본 두 개(학습_결과서.md, 전처리_결과서.md)뿐이다.
행 단위 예측 파일은 쓰지 않는다. 필요한 패키지는 numpy 하나다.

    python docs/extra_analysis.py          # 표를 화면에 찍는다
    python docs/extra_analysis.py --write  # docs/추가분석.md의 표 구간을 바꿔 쓴다
"""
import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOC = HERE / "추가분석.md"
BEGIN, END = "<!-- extra_analysis:begin -->", "<!-- extra_analysis:end -->"
SEED = 20261208          # 학습 결과서 2장의 표준 난수 시드를 그대로 쓴다
DRAWS = 2000             # 재표본 횟수
COST_RATIOS = (0.5, 1, 2, 5)   # 미탐 비용 ÷ 오탐 비용. 가정값이다


def read(name):
    # 사본의 GitHub 화면용 표시(<br>, \~, <strong>)를 되돌린 뒤 굵게 표시를 뺀다(12/13)
    text = (HERE / name).read_text(encoding="utf-8")
    text = text.replace("<br>", " ").replace("\\~", "~").replace("<strong>", "").replace("</strong>", "")
    return text.replace("**", "")


def number(text):
    return float(text.replace(",", "").replace("%", ""))


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def section(text, start, end):
    return text[text.index(start):text.index(end)]


def load():
    train = read("학습_결과서.md")
    prep = read("전처리_결과서.md")
    tn, fp, fn, tp = (int(x.replace(",", "")) for x in re.search(
        r"TN ([\d,]+), FP ([\d,]+), FN ([\d,]+), TP ([\d,]+)", train).groups())
    total, skips = (int(x.replace(",", "")) for x in re.search(
        r"유효 영상 ([\d,]+)건이고 스킵은 ([\d,]+)건", train).groups())
    top_n, top_hit = (int(x.replace(",", "")) for x in re.search(
        r"상위 10% ([\d,]+)건 중 실제 스킵은 ([\d,]+)건", train).groups())
    precision, recall = (number(x) for x in re.search(
        r"스킵 정밀도는 ([\d.]+%), 재현율은 ([\d.]+%)", train).groups())
    threshold = re.search(r"임계값 ([\d.]+) 이상", train).group(1)
    test = {}
    for line in section(train, "## 4.", "## 5.").splitlines():
        c = cells(line)
        if len(c) == 5 and re.fullmatch(r"0\.\d{4}", c[2]):
            test[(c[0], c[1])] = (number(c[2]), number(c[3]), None if c[4] == "-" else number(c[4]))
    candidates = int(re.search(r"5/3 이전 · 학습 후보 \| ([\d,]+) \|", prep).group(1).replace(",", ""))
    trainable = int(re.search(r"학습 가능 행 ([\d,]+)건", train).group(1).replace(",", ""))
    pairs = [
        ("검증 구간(5/3~5/5) 유효 영상",
         re.search(r"5/3~5/5 · 검증 \| ([\d,]+) \|", prep).group(1),
         re.search(r"5/3~5/5 유효 영상 ([\d,]+)건", train).group(1)),
        ("테스트 구간(5/6~5/8) 유효 영상",
         re.search(r"5/6~5/8 · 최종 테스트 \| ([\d,]+) \|", prep).group(1), f"{total:,}"),
        ("테스트 구간 스킵",
         re.search(r"5/6~5/8 · 최종 테스트 \| [\d,]+ \| ([\d,]+) ", prep).group(1), f"{skips:,}"),
    ]
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, total=total, skips=skips, top_n=top_n, top_hit=top_hit,
                precision=precision, recall=recall, threshold=threshold, test=test,
                candidates=candidates, trainable=trainable, pairs=pairs)


def metrics(tn, fp, fn, tp):
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1_skip = 2 * tp / (2 * tp + fp + fn)
    f1_keep = 2 * tn / (2 * tn + fn + fp)
    return precision, recall, (f1_skip + f1_keep) / 2


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return lo, hi


def table_intervals(d):
    rng = np.random.default_rng(SEED)
    counts = np.array([d["tn"], d["fp"], d["fn"], d["tp"]])
    draws = rng.multinomial(d["total"], counts / counts.sum(), size=DRAWS)
    tn, fp, fn, tp = (draws[:, i].astype(float) for i in range(4))
    precision, recall, macro = metrics(tn, fp, fn, tp)
    top = rng.binomial(d["top_n"], d["top_hit"] / d["top_n"], size=DRAWS) / d["top_n"]
    p0, r0, m0 = metrics(d["tn"], d["fp"], d["fn"], d["tp"])
    sel = d["test"][("스태킹 · 사전 선정", "B7")]
    rows = [
        ("Macro F1", f"{sel[1]:.4f}", f"{m0:.4f}", interval(macro), "{:.4f}"),
        ("스킵 정밀도", f"{d['precision']:.2f}%", f"{100 * p0:.2f}%", interval(100 * precision), "{:.2f}%"),
        ("스킵 재현율", f"{d['recall']:.2f}%", f"{100 * r0:.2f}%", interval(100 * recall), "{:.2f}%"),
        ("점수 상위 10% 실제 스킵률", f"{sel[2]:.2f}%", f"{100 * d['top_hit'] / d['top_n']:.2f}%",
         interval(100 * top), "{:.2f}%"),
    ]
    out = ["| 지표 | 결과서 값 | 혼동행렬로 다시 계산 | 95% 구간(근사) |", "| :---: | :---: | :---: | :---: |"]
    for name, reported, again, (lo, hi), fmt in rows:
        out.append(f"| {name} | {reported} | {again} | {fmt.format(lo)} ~ {fmt.format(hi)} |")
    return out


def signed(x, fmt):
    text = fmt.format(abs(x))
    if text == fmt.format(0):
        return text
    return ("+" if x > 0 else "-") + text


def table_differences(d):
    sel = d["test"][("스태킹 · 사전 선정", "B7")]
    out = ["| 비교 대상 | 피처 | AP 차이 | Macro F1 차이 | 상위 10% 실제 스킵률 차이 |",
           "| :---: | :---: | :---: | :---: | :---: |"]
    for (name, group), (ap, f1, top) in d["test"].items():
        if name.startswith("스태킹") or top is None:
            continue
        out.append(f"| {name} | {group} | {signed(sel[0] - ap, '{:.4f}')} | {signed(sel[1] - f1, '{:.4f}')} "
                   f"| {signed(sel[2] - top, '{:.2f}')}%p |")
    return out


def table_costs(d):
    neg = d["tn"] + d["fp"]
    per = 1000 / d["total"]
    out = ["| 미탐 비용 ÷<br>오탐 비용(가정) | 지금 임계값의 판정 | 모두 조치 | 아무것도 안 함 | 가장 낮은 것 "
           "| 보정된 확률이라면<br>이론 임계값 |",   # <br>: GitHub 화면 폭에 표가 들어가게(12/13)
           "| :---: | :---: | :---: | :---: | :---: | :---: |"]
    for r in COST_RATIOS:
        model = (d["fp"] + r * d["fn"]) * per
        everyone = neg * per
        nobody = r * d["skips"] * per
        best = min((model, "지금 임계값의 판정"), (everyone, "모두 조치"), (nobody, "아무것도 안 함"))[1]
        out.append(f"| {r:g} | {model:,.1f} | {everyone:,.1f} | {nobody:,.1f} | {best} | {1 / (1 + r):.4f} |")
    return out


def table_crosscheck(d):
    out = ["| 값 | 전처리 결과서 | 학습 결과서 | 차이 |", "| :---: | :---: | :---: | :---: |",
           f"| 학습 후보(전처리) / 학습 가능 행(학습) | {d['candidates']:,} | {d['trainable']:,} "
           f"| {d['candidates'] - d['trainable']:,} |"]
    for name, a, b in d["pairs"]:
        diff = int(a.replace(",", "")) - int(b.replace(",", ""))
        out.append(f"| {name} | {a} | {b} | {diff:,} |")
    hits = d["tn"] + d["fp"] + d["fn"] + d["tp"]
    out.append(f"| 혼동행렬 네 칸의 합 / 테스트 유효 영상(학습) | {hits:,} | {d['total']:,} | {hits - d['total']:,} |")
    return out


def render():
    d = load()
    parts = [
        "### 1. 테스트 지표의 95% 구간(근사)",
        "",
        *table_intervals(d),
        "",
        f"재표본 {DRAWS:,}회, 난수 시드 {SEED}. 혼동행렬 네 칸의 비율로 테스트 {d['total']:,}건을 다항 분포에서 다시 뽑았다. "
        f"상위 10% 실제 스킵률은 목록 {d['top_n']:,}건을 이항 분포에서 다시 뽑았다.",
        "",
        "### 2. 선정 모델(스태킹 + B7)과 다른 후보의 테스트 차이",
        "",
        *table_differences(d),
        "",
        "차이는 선정 모델 값에서 비교 대상 값을 뺀 것이다. +는 선정 모델이 높다는 뜻이다.",
        "",
        "### 3. 비용 시나리오(가정)",
        "",
        *table_costs(d),
        "",
        f"영상 1,000건당 비용이고 단위는 오탐 1건의 비용이다. 지금 임계값은 {d['threshold']}이다.",
        "",
        "### 4. 결과서 두 개 사이의 값 대조",
        "",
        *table_crosscheck(d),
    ]
    return "\n".join(parts)


def write(block):
    text = DOC.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    DOC.write_text(f"{head}{BEGIN}\n{block}\n{END}{tail}", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="docs/추가분석.md의 표 구간을 바꿔 쓴다")
    args = parser.parse_args()
    block = render()
    if args.write:
        write(block)
    else:
        print(block)
