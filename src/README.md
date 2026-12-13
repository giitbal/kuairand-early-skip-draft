# KuaiRand-1K 일반 추천 조기 스킵 예측

> **이 사본에 대해**: 결과서를 만든 묶음의 README 사본이다. 본문 글은 그대로 두고 아래만 바꿨다.
> - 링크 5개를 저장소 위치로 바꿨다.
>   - `preprocessing_report.md` → `../docs/전처리_결과서.md`
>   - `training_report.md` → `../docs/학습_결과서.md`
>   - `best_model.joblib` → `../models/best_model.joblib`
>   - `evidence/inference_checks.json` → `../docs/evidence/inference_checks.json`
>   - `evidence/` → `../docs/evidence/`
> - 본문의 `preprocessing_report.md`·`training_report.md`는 각각 [전처리 결과서](../docs/전처리_결과서.md)·[학습 결과서](../docs/학습_결과서.md)다. 저장소의 전처리 결과서는 제출본이라, 묶음판과 달리 35행에 3초 기준의 논문 근거가 더해져 있다.
> - 본문 명령은 묶음 폴더 하나에 모든 파일이 있을 때 기준이다. 이 저장소에서는 모델이 `models/`에 있으므로, 이 폴더(`src/`)에서 실행할 때 `--model ../models/best_model.joblib`을 붙인다. 예: `python -B best_model.py --model ../models/best_model.joblib --input example_input.json`
> - 표 2개를 가운데 정렬로 바꿨다(구분 줄만).
> - GitHub 화면에서 낱말이 잘리지 않게, 넓은 표 칸의 띄어쓰기 몇 곳을 줄바꿈(`<br>`)으로 바꿨다. 글자는 그대로다.
> - GitHub가 굵게로 읽지 못하는 `**79.86%**였다`의 굵게 표시를 `<strong>`으로 바꿨다. 글자는 그대로다.
> - 이 폴더의 `requirements.txt`는 묶음의 학습·재현 환경이다. 앱 배포용은 저장소 맨 위 [`requirements.txt`](../requirements.txt)다.

## 프로젝트 계획

일반 추천 영상이 노출된 시점에, 시청 초반에 스킵될 위험이 큰 후보를 선별하는 이진 분류 실습이다. 예측 단위는 영상 로그 한 건이다. 길이·재생시간이 모두 양수인 영상에서 `play_time_ms < min(3000, duration_ms)`일 때 조기 스킵으로 정의한다.

| 단계 | 계획과 검토 기준 |
| :---: | :---: |
| 데이터와 EDA | KuaiRand-1K의 일반 추천 로그 2개와 기본 영상 메타데이터를 사용한다.<br>기록 시각 동률, 중복, 재생시간·길이의 0값, 초과 재생, 결측과 출처를 확인한다. |
| 피처와 누수 통제 | 예측 시점의 영상 맥락과 확인 가능한 과거 반응을 사용한다.<br>중복을 제거하고 같은 사용자·시각을 묶는다. 날짜순으로 학습·조정·평가를 분리한다. |
| 모델 비교 | 무정보 점수와 HGB + B5를 비교 기준으로 둔다. 기존 HGB, 로지스틱 회귀,<br>Random Forest, MLP 및 4개 결합 방식을 같은 시간순 개발 폴드에서 비교한다. |
| 모델 선정 | 3개 개발 폴드 평균 Macro F1을 최대화하고 동점이면 평균 AP를 쓴다.<br>최종 테스트 전에 후보와 설정을 고정한다. |
| 최종 검증 | 2022년 5월 6~8일 일반 추천 테스트 896,857건에서 AP,<br>Macro F1, 상위 10% 실제 스킵률을 평가한다. |
| 활용 | 모델 점수 상위 영상을 우선 검토한다.<br>실제 추천 변경을 판단할 때는 새 기간 검증과 대조 실험을 별도 단계로 둔다. |

## 최종 확인 결과

개발에서 선택된 기준은 **스태킹 + B7**다. 일반 추천 테스트 AP는 **0.6643**(상수 기준 **0.3746**), Macro F1은 **0.6902**, 상위 10% 실제 스킵률은 <strong>79.86%</strong>였다. <!-- src: L83, L84 -->

## 제출 자료

| 산출물 | 파일 |
| :---: | :---: |
| ① 인공지능 데이터 전처리 결과서 | [preprocessing_report.md](../docs/전처리_결과서.md) |
| ② 인공지능 학습 결과서 | [training_report.md](../docs/학습_결과서.md) |
| ③ 학습된 인공지능 모델 | [best_model.joblib](../models/best_model.joblib), [로딩·추론 코드](best_model.py), [추론 검증](../docs/evidence/inference_checks.json) |

[evidence](../docs/evidence/)에는 처리 건수·실험 이력·선택 기록·평가 결과가 있다. 전처리된 영상 행과 원본 CSV는 경로를 지정해 읽는다.

## 재현 방법

Python 3.12 환경에서 이 디렉터리를 연다. 원본 CSV 두 개와 영상 기본 메타데이터가 들어 있는 KuaiRand-1K의 `data/` 경로를 지정한다. 전처리와 학습에는 각각 새 출력 폴더를 사용한다.

```sh
python -m pip install -r requirements.txt
python -B preprocess.py --data /path/to/KuaiRand-1K/data --output work/features
python -B train.py --features work/features --output work/run
python -B verify_inference.py --features work/features --model work/run/best_model.joblib --output work/inference_checks.json
```

## 애플리케이션에서 점수 계산

`example_input.json`은 실제 요청 형식을 보여 주는 합성 예시다. 필드는 `preprocessing_report.md`의 피처 정의에 따른다. `best_model.py`를 아래처럼 호출하거나 같은 경로에서 `load_model()`과 `predict_records()`를 가져와 모델을 한 번 로드한 뒤 재사용한다.

```sh
python -B best_model.py --input example_input.json
```

```python
from best_model import load_model, predict_records

model = load_model("best_model.joblib")
predictions = predict_records(model, feature_rows)
```

한 건마다 `score`, `early_skip`, `threshold`를 반환한다. 점수 **0.4119879467215467 이상**을 조기 스킵으로 분류한다. `score`는 위험 순위를 매기는 모델 점수다. 앱은 영상별 피처를 제공하고, 노출·반응 시각으로 같은 방식의 과거 묶음을 계산한 후 모델을 호출한다. 이력이 없는 비율에는 `null`을 쓰고, 과거 관측 수가 입력에 포함될 때는 0을 쓴다. 만료되거나 알 수 없는 메타데이터도 `null`로 전달할 수 있다. 이 프로젝트에서 생성한 신뢰할 수 있는 모델 파일을 같은 버전의 환경에서 로드한다.
