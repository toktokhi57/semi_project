# OTT 구독 가치·참여도·이탈 예측 — 11개국 이용행태 설문 분석

해외 OTT 이용행태조사(2022~2024, 11개국, 원자료 17,056명)로 **어떤 고객이 얼마나 쓰고(참여도), 얼마나 내며(가치), 떠나는가(이탈)**를 분석한 프로젝트입니다.
데이터 정제와 기본 모델링에서 시작해, 변수 선정 → 세그멘테이션 → 모델 재설계까지 14번의 버전을 반복하며 진행했습니다.

> 이 저장소는 **분석 코드와 결과 이미지**를 담고 있습니다. 원자료와 가공 데이터(CSV)는 포함하지 않았습니다. ([데이터](#데이터) 참고)

---

## 핵심 결과

| 구분 | 내용 | 결과 |
|---|---|---|
| 변수 선정 | 18개 변수 153쌍 전수 연관강도 분석 | 결제금액·이용시간을 타겟으로 선정 |
| STAGE A | 결제금액 × 이용시간 4세그먼트 (AdaBoost) | test macro F1 **0.5205**, gap 0.026 |
| STAGE B | 단일축 이진분류 재설계 — 참여도(이용시간) | test macro F1 **0.772**, ROC-AUC 0.860 |
| STAGE B | 단일축 이진분류 재설계 — 가치(결제금액) | test macro F1 **0.692**, ROC-AUC 0.774 |
| 국가명 효과 | 모델고정 페어비교 (7개 모델 × 2상태 = 14쌍) | 가치 +0.060 (14/14쌍), 참여도 +0.010 (14/14쌍) |

**한 줄 결론:** 이용시간 기준은 국가와 무관하게 공통으로 쓸 수 있지만, 결제금액 기준은 국가별로 다시 잡아야 합니다. 같은 분석 절차를 두 축에 똑같이 적용해도 국가 의존도는 전혀 다르게 나왔습니다.

### 이 결론이 나온 과정

1. **4클래스 결합 세그멘테이션의 한계 발견 (STAGE A)**
   성능은 준수했지만(macro F1 0.52) 변수중요도가 `하루평균이용시간(주말)` 51.1% + `국가명` 41.6% = **92.7%** 로 두 변수에 쏠렸고, 단일 split 1위(RF)가 5-fold 교차검증에서는 Voting에 밀렸습니다. 튜닝을 더 하는 대신 문제 정의를 바꾸기로 했습니다.
2. **이진분류로 재설계 (STAGE B)**
   이용시간 단독 이진분류는 튜닝 전 기본 RF만으로 test F1 0.773이 나와 4클래스 최고 성능(0.586)을 크게 넘었습니다.
3. **국가명을 넣을지 판단**
   "포함 1등 모델 vs 제외 1등 모델"을 비교하면 알고리즘 차이가 섞입니다(혼입). 같은 모델끼리 포함/제외를 쌍으로 비교하는 방식으로 바꿨고, 판단 기준은 0.02(교차검증 표준편차 0.004~0.013의 1.5~4배)로 두었습니다.
4. **과적합 통제로 최종 모델 선정**
   RF 계열은 gap이 0.20~0.33으로 컸고, AdaBoost(`balanced_tuned`)는 모든 조합에서 gap이 0.03을 넘지 않아 두 타겟 모두 AdaBoost로 통일했습니다.

| STAGE A 최종 모델 Confusion Matrix | STAGE A 변수중요도 |
|---|---|
| <img src="images/stage_a_final_confusion_matrix.png" width="380"> | <img src="images/stage_a_final_feature_importance.png" width="380"> |

STAGE B 최종 모델(AdaBoost, `balanced_tuned`)의 타겟별 Confusion Matrix — 왼쪽부터 참여도(국가명 제외), 이탈방어(국가명 포함), 가치(국가명 포함), 시청형태(국가명 제외)

<img src="images/stage_b_confusion_matrix_v14.png" width="900">

---

## 프로젝트 구성

```
.
├── 01_preprocessing_modeling/        # 전처리 + 기본 이진분류
├── 02_early_experiments/             # 초기 실험 코드 (exp01~07)
├── 03_features_and_correlation/      # 파생변수, 변수 간 연관강도 계산
├── 04_stage1_churn_segments/         # v2~v7   해지경험 × 신규OTT행동 세그멘테이션
├── 05_stage_a_value_engagement/      # v8~v10  결제금액 × 이용시간 4세그멘테이션
├── 06_stage_b_country_dependence/    # v11~v14 단일축 이진분류 + 국가명 포함/제외 비교
├── 07_exploratory/                   # 3대 행동 기반 예측 (탐색용)
└── images/
```

| 폴더 | 버전 | 내용 |
|---|---|---|
| `01_preprocessing_modeling` | — | `ott_preprocessing.py`: 정제된 통합 데이터(17,056행 × 20열)를 인코딩하고 타겟 2개(해지경험유무, 신규OTT등장시행동)로 분리. `ott_modeling.py`: 두 타겟에 대한 이진분류와 평가 (ROC, Confusion Matrix) |
| `02_early_experiments` | — | `exp01~04`: 타겟 `해지경험유무` — 라벨 인코딩(RF·GB), 원-핫, 로지스틱 회귀 + GridSearchCV. `exp05~07`: 타겟 `신규OTT등장시행동` — `모르겠다` 응답을 분리한 뒤 RF·GB, 로지스틱 회귀, 계수 기반 중요도 |
| `03_features_and_correlation` | — | `pairwise_association_strength.py`: 18개 변수 전 쌍의 연관강도 계산 (Cramér's V, Spearman, Rank Biserial, Freeman's Theta). `segment_association_test.py`: 세그먼트와 변수 간 연관 검정. `make_clean_strategy_dataset.py`: 파생변수·범주 재구성 실험 |
| `04_stage1_churn_segments` | v2~v7 | 전환의향·해지경험·피로도로 만든 완전요인설계 세그먼트(2×2, 2×2×2)를 트리 모델 8종으로 예측. 이 방식은 macro F1 0.42에 그침 |
| `05_stage_a_value_engagement` | v8~v10 | **방향 전환:** 연관강도 분석 결과를 근거로 결제금액 × 이용시간 2×2 세그먼트로 재설계 |
| `06_stage_b_country_dependence` | v11~v14 | 4클래스 대신 축별 이진분류. v14에서 국가명 포함/제외를 모델고정 페어비교로 검증. `v14_model_performance.csv`에 타겟 4개 × 국가명 2변형 × 모델별 성능 104행 |
| `07_exploratory` | — | 3대 행동(전환의향·해지경험·피로도) 기반 4세그먼트 예측 (CatBoost 등) |

---

## 분석 방법

- **변수 선정:** 변수쌍 유형별로 다른 지표를 써서 153쌍을 모두 0~1 척도로 맞춤. 표본이 커서 거의 모든 검정이 p<0.001이므로 p-value 대신 **효과크기**로 판단
- **평가 지표:** 세그먼트 크기가 18.1%~40.6%로 불균등해서 accuracy 대신 **macro F1**, 보조로 비즈니스 가중 F1 (이탈위험 0.35 / 업셀 0.30 / 파워유저 0.20 / 저관여 0.15)
- **불균형 처리:** `class_weight`를 고정하지 않고 `None` vs `balanced`를 그리드서치 옵션으로 두어 데이터가 선택하게 함. XGBoost는 `sample_weight` 적용/미적용을 각각 실행
- **과적합 통제:** train–test gap < 0.05인 후보만 남기고 그 안에서 test F1 최고 모델 선택
- **표본 정제:** 17,056명 → `모르겠다` 응답 313건 제외 → 16,743명 → 논리 모순 응답(1인 가구인데 자녀 동거 등) 116건 제거 → **16,627명**. 모순 응답을 결측치 대치보다 먼저 제거해 대치값이 오염되지 않게 함

---

## 한계와 주의점

- **횡단면 설문 데이터**라 시간에 따른 이탈을 직접 관측하지 못합니다. `해지경험유무`는 과거 경험 응답입니다.
- 두 타겟 모두 **1위 변수가 압도적**입니다. 참여도는 `하루평균이용시간(주말)`(0.511), 가치는 `국가명`(0.416)입니다. 주중·주말 이용시간은 연관강도가 0.6965로 거의 같은 신호라, 참여도 성능에는 근사 동어반복이 일부 섞여 있습니다. 가치 모델은 개인 수준 차별화보다 국가별 가격표 조회에 가깝습니다.
- 클래스별 F1은 0.6~0.8 구간으로 좁아졌지만 완전한 균형은 아니라, "실무적으로 쓸 만한 수준의 개선"으로 해석했습니다.
- 4클래스 STAGE A는 성능이 준수해도 교차검증에서 순위가 흔들렸습니다. 최종 결론은 STAGE B에 근거합니다.
- 코드 상단 docstring은 **그 버전을 작성하던 시점의 기록**입니다. 이후 분석에서 수치가 바뀐 부분이 있어(예: v8 docstring의 변수 순위) 최종 수치는 이 README를 기준으로 봐 주세요.
- `v14_model_performance.csv`는 타겟 4개(참여도·이탈방어·가치·시청형태)를 포함하지만, 최종 결론은 참여도·가치 2개 타겟 기준입니다.

---

## 데이터

원자료는 **방송미디어통신위원회 「해외 OTT 이용행태조사」(2022·2023·2024)** 입니다. 공공데이터포털에서 받을 수 있습니다.
https://www.data.go.kr/data/15128043/fileData.do

용량과 이용 조건 때문에 원자료와 정제 데이터는 저장소에 올리지 않았습니다. 코드가 읽는 파일은 다음과 같습니다.

| 파일 | 쓰는 곳 | 설명 |
|---|---|---|
| `ott_unified_2022_2024_cleaned_euckr.csv` | `01_preprocessing_modeling/ott_preprocessing.py` | 3개년 11개국 원자료에서 공통 20개 컬럼을 추출해 통합·정제한 파일 (17,056행) |
| `ott_encoded_final.csv` | `01_preprocessing_modeling/ott_modeling.py` | `ott_preprocessing.py`의 출력 |
| `ott_clean_filtered.csv` | `02_early_experiments/`와 `03`~`07` 전체 | 통합 데이터를 정제한 분석용 파일 (cp949 인코딩) |

> 통합·정제 단계(3개년 컬럼 매핑, 국가·연도별 환율 적용, 금액 구간 통일)의 코드는 저장소에 포함하지 않았습니다.

---

## 실행 방법

```bash
pip install -r requirements.txt
```

1. 필요한 CSV를 **스크립트를 실행하는 폴더(작업 디렉터리)** 에 둡니다. 경로가 코드에 하드코딩되어 있지 않고 파일명만 씁니다.
2. 기본 모델링: `ott_preprocessing.py` → `ott_modeling.py`
3. 이후 단계: 폴더 번호 순서, 버전 순서대로 (`v2` → … → `v14`). 각 파일은 독립 실행되며 앞 버전의 출력에 의존하지 않습니다.

그래프 한글 폰트는 Windows 기준 `Malgun Gothic`으로 지정되어 있습니다. Mac에서는 `AppleGothic`으로 바꿔 주세요.

---

## 기술 스택

Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · LightGBM · CatBoost · matplotlib

## 참고

- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12.
- Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
- Kerby (2014). The simple difference formula: An approach to teaching nonparametric correlation. *Comprehensive Psychology* 3.
- Freeman (1965). *Elementary Applied Statistics*. Wiley.
