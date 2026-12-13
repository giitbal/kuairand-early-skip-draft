# 데이터시트: KuaiRand-1K (이 프로젝트에서 쓴 부분)

원본 데이터는 이 저장소에 올리지 않는다. 받는 법과 확인 방법, 열의 뜻만 적는다. 틀은 *Datasheets for Datasets*(Gebru 외)의 7범주를 따랐다. 데이터를 만든 쪽만 알 수 있는 항목은 "데이터시트 작성자가 모름"으로 적는다.

- "공개 자료 기준"은 KuaiRand 제작자의 README에 적힌 값이고, 우리가 다시 세지 않았다.
- "직접 확인"은 [전처리 결과서](../docs/전처리_결과서.md)에 적힌, 팀이 원본을 읽어 센 값이다.

## 한눈에 보기

| 항목 | 내용 |
| :---: | :---: |
| 데이터 | KuaiRand-1K (KuaiRand의 사용자 1,000명 판) |
| 배포처 | [Zenodo 레코드 10439422](https://zenodo.org/records/10439422) |
| 라이선스 | 표기가 두 가지다. [아래 6절](#6-distribution-배포와-라이선스) |
| 이 프로젝트가 쓴 파일 | `log_standard_4_08_to_4_21_1k.csv`,<br>`log_standard_4_22_to_5_08_1k.csv`, `video_features_basic_1k.csv` |
| 쓰지 않은 파일 | `log_random_4_22_to_5_08_1k.csv`(무작위 노출 기록),<br>`user_features_1k.csv`, `video_features_statistic_1k.csv` |
| 분석용 로그(직접 확인) | 사용자 1,000명, 6,657,061행 |
| 팀이 쓴 원본 | 공식 압축과 바이트까지 같다([받은 원본 확인](#받은-원본-확인-2026-12-13)) |

## 받는 법

저장소 맨 위에서 실행한다. 압축을 풀면 공개 자료 기준 4.3GB다.

```bash
mkdir -p data/raw && cd data/raw
wget https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz
md5sum KuaiRand-1K.tar.gz        # macOS는 md5 KuaiRand-1K.tar.gz
# 6b0b9c8222d67fcd4c676218edca3f1f 이 나와야 한다
tar -xzvf KuaiRand-1K.tar.gz
```

- `data/` 아래 파일은 `.gitignore`가 막는다. 이 `README.md`와, 앱 담당이 만들면 `data/sample/`(앱 예시용 합성 입력)만 올린다. 원본 행을 옮긴 예시는 넣지 않는다.
- 전처리 코드는 `--data`로 준 폴더에서 세 파일 이름만 읽는다([묶음 README의 재현 방법](../src/README.md#재현-방법)).
- 원본을 저장소에 넣지 않는 까닭: 이 프로젝트가 쓴 세 파일은 공개 자료 기준 368MB, 481MB, 368MB로, 하나하나가 GitHub의 한 파일 한도(100 MiB)를 넘는다. 원본을 다시 배포하지 않는 쪽이 라이선스 표기 문제(6절)도 피한다. <!-- src: K150, K151, K153 -->

### 받은 원본 확인 (2026-12-13)

- 팀 Drive 공유 폴더의 `KuaiRand-1K.tar.gz`는 md5가 위의 공식 값과 같다.
- 그 압축을 풀어 나온 CSV 6개와, 팀이 Drive에 풀어 둔 CSV 5개(`video_features_statistic_1k.csv`는 풀어 두지 않음)는 바이트까지 같다.
- 이 원본으로 [`src/preprocess.py`](../src/preprocess.py)를 다시 돌리면 [`preprocessing_audit.json`](../docs/evidence/preprocessing_audit.json)과 바이트까지 같은 기록이 나온다(README [15절](../README.md#15-재현-방법)).

받은 파일을 확인하려면 압축을 푼 `KuaiRand-1K/data/` 폴더에서 아래 값을 `checksums.sha256`으로 저장하고 `shasum -a 256 -c checksums.sha256`을 실행한다(리눅스는 `sha256sum -c`).

```text
355355897a84baa4df26b78b0271bb9a27b127a39cd7aa4a898cf86db0bc1810  log_standard_4_08_to_4_21_1k.csv
548daf771e54e2b73086cc8e7c6f56787d44421f5026c2100421810e47ae9dd4  log_standard_4_22_to_5_08_1k.csv
18cb8b9133635a5e53d4e33b1644137b8673b615cc1aaa500b6d3d09695efae3  video_features_basic_1k.csv
e98841eabb3b078c812c4646bf0c5e3f0c947a4183dd950cb091e32377b9a849  log_random_4_22_to_5_08_1k.csv
07813068ac9ca1071dd456c6d84bd20d0dd81a8ff6596a22e1bbe2b12dc5ea6d  user_features_1k.csv
5951175389697705dec4a4f992f891f0df3d32584b024f63e96191dc9f0939c5  video_features_statistic_1k.csv
```

위의 세 줄이 이 프로젝트가 쓴 파일이다.

## 1. Motivation (만든 목적)

- 제작자 설명(공개 자료 기준): 짧은 영상 앱 Kuaishou의 추천 기록에서 모은 순차 추천 데이터다. 일반 추천 피드에 무작위로 노출한 영상의 상호작용을 넣었다는 점을 첫 특징으로 든다.
- 만든 사람과 지원: 논문 저자(아래 인용). 자금 지원은 데이터시트 작성자가 모름.
- 이 프로젝트가 쓴 목적: 추천될 영상 한 건의 조기 스킵 예측. 이 목적은 제작자가 든 용도와 다르다(5절).

## 2. Composition (구성)

- 한 행은 사용자 한 명이 영상 한 건과 만난 기록(상호작용)이다.
- 공개 자료 기준: KuaiRand-1K는 27K판에서 사용자 1,000명을 무작위로 뽑고 관련 없는 영상을 뺀 판이다. 15개 추천 정책의 상호작용은 11,713,045건이고, 영상은 4,369,953개다. <!-- src: K89, K102 -->
- 직접 확인: 분석용 일반 추천 로그는 사용자 1,000명, 6,657,061행이다. 품질 점검 결과(중복, 0ms 재생, 영상 길이를 넘는 재생 등)는 [전처리 결과서 2장](../docs/전처리_결과서.md#2-eda와-품질-처리)에 있다.
- 식별 정보: 제작자는 `user_id`와 `video_id`를 다시 번호 매겼다고 적었다. 이 프로젝트는 두 ID를 모델 입력에 쓰지 않는다([전처리 결과서 3장](../docs/전처리_결과서.md#3-피처-엔지니어링과-근거)).
- 쓰지 않은 파일과 까닭
  - `log_random_*`(무작위 노출 기록): 공개 자료 기준 KuaiRand-1K의 무작위 정책 기록은 사용자 1,000명, 영상 7,388개, 상호작용 43,028건이다. 결과서는 일반 추천 기록만 다룬다. <!-- src: K103 -->
  - `video_features_statistic_1k.csv`: 제작자 설명에 따르면 영상마다 한 달 동안의 하루·장면별 평균 통계다. 노출 뒤의 반응이 평균에 섞일 수 있어서, 노출 시점의 예측 입력으로 쓰면 누수가 될 수 있다. 결과서에는 이 파일을 쓰지 않은 까닭이 없고, 이 문장은 데이터시트 작성자의 해석이다.
  - `user_features_1k.csv`: 공개 자료 기준 사용자 특성 30개(활동 정도, 팔로우·팬 수 구간, 가입 기간, 암호화된 범주 특성 등)다. 결과서에는 쓰지 않은 까닭이 없다. <!-- src: K102 -->
- 시각: 결과서는 원본 시각을 UTC+8로 해석했다. 파일 이름의 날짜는 4/22부터지만, UTC+8로 바꾸면 가장 이른 학습 행은 4/21 23시대다([전처리 결과서 4장](../docs/전처리_결과서.md#4-시간순-분리와-누수-점검)).

## 3. Collection process (수집)

- 제작자 설명(공개 자료 기준): Kuaishou 앱의 추천 기록에서 모았다. 무작위 노출 단계에서는 추천된 영상이 같은 확률로 후보 풀의 무작위 영상으로 바뀔 수 있었고, 최종 결과에서 약 0.37%의 상호작용이 바뀌었다.
- 기간: 일반 추천 로그는 2022년 4월 8일\~4월 21일, 4월 22일\~5월 8일의 두 파일이다(파일 이름과 제작자 설명 기준).
- 수집 동의 절차, 정책별 표본 추출의 세부, 기록 누락 여부: 데이터시트 작성자가 모름.

## 4. Preprocessing / cleaning / labeling (가공)

- 이 프로젝트가 한 처리(일반 추천만 사용, 완전 중복 제거, 조기 스킵 라벨, 피처 계산, 시간순 분할)는 [전처리 결과서](../docs/전처리_결과서.md)에 근거와 함께 있다.
- 가공본(Parquet)은 올리지 않는다. 원본에서 다시 만드는 코드는 결과서 묶음의 [`src/preprocess.py`](../src/preprocess.py)다.

## 5. Uses (쓰임)

- 제작자가 든 용도: 엄밀한 순차 기록이 필요한 연구(off-policy evaluation, 강화학습, 긴 순차 추천)와 추천의 편향 보정(debiasing) 연구.
- 이 프로젝트의 쓰임: 수업 프로젝트의 조기 스킵 예측. 결과를 다른 서비스나 다른 기간에 그대로 옮길 수 있는지는 검증하지 않았다.
- 하지 않을 것: ID와 행동 기록으로 개인을 다시 알아내려는 시도.

## 6. Distribution (배포와 라이선스)

| 채널 | 라이선스 표기 | 확인 |
| :---: | :---: | :---: |
| Zenodo 레코드(배포 파일이 있는 곳) | CC BY 4.0 (`cc-by-4.0`) | Zenodo 레코드 API(2026-12-13 조회) |
| KuaiRand GitHub 저장소 `LICENSE` | CC BY-SA 4.0 | GitHub 저장소 README 배지와<br>LICENSE(2026-12-13 조회) |

- 두 표기 가운데 어느 쪽이 우선하는지는 이 데이터시트가 단정하지 않는다.
- 이 저장소는 원본을 다시 배포하지 않는다. 출처와 인용만 적는다.
- 이 저장소 코드의 라이선스는 데이터 라이선스와 별개다. 〔확인 필요: 팀이 정함〕

## 7. Maintenance (관리)

- 무결성: `KuaiRand-1K.tar.gz`의 md5 `6b0b9c8222d67fcd4c676218edca3f1f`. KuaiRand README와 Zenodo 레코드 API의 값이 같다(2026-12-13 확인).
- 팀이 받은 날과 sha256: 팀 Drive 공유 폴더에 올라온 날은 2026-12-07(Drive 파일 기록)이다. sha256은 [받은 원본 확인](#받은-원본-확인-2026-12-13)의 값과 같다(2026-12-13 확인).
- 제작자의 갱신 계획: 데이터시트 작성자가 모름. 제작자 README는 영상 범주·자막 보조 파일 두 개를 따로 안내한다(이 프로젝트는 쓰지 않음).

## 원본 열 사전

뜻은 KuaiRand README의 표를 옮긴 것이다. "이 프로젝트에서" 칸은 결과서의 용어(재생시간, 영상 길이, 기록 시각, 화면 코드 등)를 원본 열에 짝지은 것이다. 결과서에 열 이름이 그대로 나오는 것은 `duration_ms`, `tab`, `video_type`이고, 나머지 짝은 뜻으로 맞춘 추정이다.

### 일반 추천 로그 `log_standard_*.csv`

| 열 | 뜻 | 형식 | 이 프로젝트에서 |
| :---: | :---: | :---: | :---: |
| `user_id` | 사용자 ID. 원문 설명은 "The ID of the video."로<br>적혀 있는데, 오기로 보인다 | int64 | 이력 집계 단위.<br>모델 입력에는 없음 |
| `video_id` | 영상 ID | int64 | 영상 메타데이터와 잇는 키.<br>모델 입력에는 없음 |
| `date` | 상호작용 날짜 | int64 | 모델 입력에는 없음 |
| `hourmin` | 상호작용 시각(원문 표기 "format: HHSS") | int64 | 모델 입력에는 없음 |
| `time_ms` | 상호작용 시각(밀리초 타임스탬프) | int64 | 기록 시각: 시간순 정렬·분할,<br>기록 간격,<br>현지 시간대 `hour_utc8` |
| `is_click` | 이진 신호. 두 칸 화면에서는 클릭,<br>한 칸 화면에서는 유효 재생(7,000 ms 이하<br>영상은 끝까지, 더 긴 영상은 7,000 ms 넘게 재생) <!-- src: K189 --> | int64 | 모델 입력·라벨에 없음 |
| `is_like` | 좋아요를 눌렀는지 | int64 | 모델 입력·라벨에 없음 |
| `is_follow` | 작성자를 팔로우했는지 | int64 | 모델 입력·라벨에 없음 |
| `is_comment` | 댓글을 썼는지 | int64 | 모델 입력·라벨에 없음 |
| `is_forward` | 영상을 전달했는지 | int64 | 모델 입력·라벨에 없음 |
| `is_hate` | 싫어요를 표시했는지 | int64 | 모델 입력·라벨에 없음 |
| `long_view` | 이진 신호. 오래 본 경우(18,000 ms 이하 영상은<br>끝까지, 더 긴 영상은 18,000 ms 이상 재생) <!-- src: K195 --> | int64 | 모델 입력·라벨에 없음 |
| `play_time_ms` | 사용자의 시청 시간(밀리초) | int64 | 재생시간:<br>조기 스킵 라벨과 과거 반응 이력.<br>현재 영상의 값은 입력에서 뺌 |
| `duration_ms` | 영상 길이(밀리초) | int64 | 입력 `duration_ms`,<br>짧은 영상의 라벨 기준 |
| `profile_stay_time` | 작성자 프로필에 머문 시간 | int64 | 모델 입력·라벨에 없음 |
| `comment_stay_time` | 댓글 창에 머문 시간 | int64 | 모델 입력·라벨에 없음 |
| `is_profile_enter` | 작성자 프로필에 들어갔는지 | int64 | 모델 입력·라벨에 없음 |
| `is_rand` | 무작위 개입으로 노출된 영상인지 | int64 | 결과서는 일반 추천 기록만 썼다.<br>거른 방법은 표 아래에 적었다 |
| `tab` | 상호작용이 일어난 장면(추천 화면, 앱 첫 화면 등).<br>원문 범위 [0,14] | int64 | 화면 코드: 입력 `tab` |

`is_rand`를 거른 방법은 결과서에 없다. 전처리 코드는 일반 추천 로그 파일 두 개(`log_standard_*`)만 읽고([`src/preprocess.py`](../src/preprocess.py)의 `FILES`), 학습 코드는 피처 표에 `is_rand`가 참인 행이 하나라도 있으면 멈춘다([`src/train.py`](../src/train.py)의 `table`).

### 영상 기본 정보 `video_features_basic_1k.csv`

| 열 | 뜻 | 형식 | 이 프로젝트에서 |
| :---: | :---: | :---: | :---: |
| `video_id` | 영상 ID | int64 | 로그와 잇는 키 |
| `author_id` | 영상 작성자 ID | int64 | 모델 입력에 없음 |
| `video_type` | 영상 유형(NORMAL 또는 AD) | str | 입력 `video_type` |
| `upload_dt` | 업로드 날짜 | str | 입력 `upload_age_days`(노출일<br>기준 업로드 경과일) |
| `upload_type` | 업로드 방식 | str | 모델 입력에 없음 |
| `visible_status` | 지금 앱에서 보이는 상태 | int | 모델 입력에 없음 |
| `video_duration` | 영상 길이(밀리초) | Int64 | 모델 입력에 없음(길이는<br>로그의 `duration_ms`를 씀) |
| `server_width`, `server_height` | 서버에 저장된 영상의 가로·세로 | int64 | 모델 입력에 없음 |
| `music_id`, `music_type` | 배경음악 ID와 유형 | int64 | 모델 입력에 없음 |
| `tag` | 영상의 주요 범주(라벨) 목록 | str | 입력 `first_tag`(첫 태그) |

### 공식 시청 신호와 이 프로젝트의 라벨

KuaiRand는 시청 시간으로 정한 신호를 셋 둔다. 이 프로젝트의 조기 스킵 라벨은 그 가운데 `short_time_play`와 같은 꼴이다.

| 신호 | 정의 | 있는 곳 | 이 프로젝트에서 |
| :---: | :---: | :---: | :---: |
| 조기 스킵<br>(이 프로젝트) | 길이·재생시간이 양수인 영상에서<br>재생시간 < min(3초, 영상 길이) | 전처리가<br>만든 라벨 | 정답 |
| `short_time_play` | `play_duration < min(3s, video_duration)` <!-- src: K282 --> | 영상 통계 파일 | 같은 꼴. 파일은 안 씀 |
| 유효 재생<br>(`is_click`) | 한 칸 화면에서 7,000 ms 이하 영상은 끝까지,<br>더 긴 영상은 7,000 ms 넘게 <!-- src: K189 --> | 로그 | 쓰지 않음 |
| `long_view` | 18,000 ms 이하 영상은 끝까지,<br>더 긴 영상은 18,000 ms 이상 <!-- src: K195 --> | 로그 | 쓰지 않음 |

- 조기 스킵은 짧게 본 쪽(부정 신호)이고, 유효 재생과 `long_view`는 길게 본 쪽(긍정 신호)이다.
- 두 쪽은 서로 반대말이 아니다. 7초보다 긴 영상을 3초 이상 7초 이하로 본 시청은 조기 스킵도 유효 재생도 아니다.
- 학습 구간에서 집단별 스킵률을 센 결과(영상 길이 구간의 경계로 7초·18초를 씀)는 [추가 분석 6절](../docs/추가분석.md#6-학습-구간의-스킵비스킵-차이원본으로-다시-만든-피처-표)에 있다.

모델 입력 17개의 계산 방법은 [전처리 결과서 3장](../docs/전처리_결과서.md#3-피처-엔지니어링과-근거)과 [모델 카드](../models/README.md#입력과-출력)에 있다.

## 인용

```bibtex
@inproceedings{gao2022kuairand,
  title = {KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos},
  author = {Gao, Chongming and Li, Shijun and Zhang, Yuan and Chen, Jiawei and Li, Biao and Lei, Wenqiang and Jiang, Peng and He, Xiangnan},
  url = {https://doi.org/10.1145/3511808.3557624},
  doi = {10.1145/3511808.3557624},
  booktitle = {Proceedings of the 31st ACM International Conference on Information and Knowledge Management},
  series = {CIKM '22},
  location = {Atlanta, GA, USA},
  numpages = {5},
  year = {2022},
  pages = {3953–3957}
}
```

- KuaiRand 저장소: <https://github.com/chongminggao/KuaiRand>
- 데이터시트 틀: Gebru, T. 외. *Datasheets for Datasets*. <https://arxiv.org/abs/1803.09010>
