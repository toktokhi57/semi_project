# -*- coding: utf-8 -*-
"""
OTT 고객 세그먼테이션 v2 — 선험적 세그멘테이션(A Priori Segmentation) + 트리모델 8종 튜닝(cv=3)

v1 대비 변경 사항
    [수정1] '비대칭적 단순화' 제거 → 완전요인설계(full factorial)로 대체.
      기존 if-elif 우선순위 규칙(전환의향=0이면 나머지 변수 무시하고 무조건 Seg3 등)을
      버리고, 3개 변수를 모두 대등하게 반영하는 2x2x2 완전요인 조합(SEG_3VAR, 8종) 및
      비교용으로 2x2 매트릭스(SEG_2VAR, 4종)를 함께 만든다. 어느 쪽도 특정 변수가
      다른 변수를 "무시하게" 만드는 우선순위 규칙이 없다 — 모든 조합이 대등하게 하나의
      고유 세그먼트로 매핑된다.
    [수정2] 의미적으로 모순인 응답 제거 — 가구원수=1명인데 자녀동거여부=예인 116건
      (전체의 0.69%)은 논리적으로 성립할 수 없는 응답(자녀와 동거한다면서 가구원이
      본인 1명뿐이라는 모순)이라 원본 로드 직후, 결측치 대체보다도 먼저 제거한다.
    [수정3] 개방형 구간(6시간 이상, USD 20,000이상 등) 대푯값 처리는 '직전 구간과 동일한
      폭'을 가정해 중앙값을 쓰는 기존 방식을 유지하되, 이 값이 구조적으로 실제 평균보다
      낮게 잡힐 수 있다는 점(하단 발화 참고)을 SENSITIVITY_CHECK로 확인할 수 있게 했다.
    [수정4] 'Entropy=1.0' 표현 완전 삭제. 이 라벨은 통계적으로 "추정"된 군집이 아니라
      연구자가 정한 규칙으로 "정의"된 라벨이므로, 방법론적으로는 엔트로피 같은
      확률적 적합도 지표가 애초에 적용되지 않는다. 아래 채팅 답변에서 올바른
      전문용어(선험적 세그멘테이션/A Priori Segmentation)를 설명한다.

※ pip install scikit-learn xgboost lightgbm catboost matplotlib 필요
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════════════
# PART A. 데이터 로드 + 모순 응답 제거 + 결측치 처리
# ══════════════════════════════════════════════════════════════════════════

# df = pd.read_csv('ott_clean_filtered.csv', encoding='cp949')
df = pd.read_csv('ott_clean_filtered.csv', encoding='cp949')


# ── A-1. [수정2] 의미적 모순 응답 제거 ──────────────────────────────────
# 가구원수=1명(본인 혼자) & 자녀동거여부=예(자녀와 동거) → 논리적으로 양립 불가능.
n_before = len(df)
contradiction_mask = (df['가구원수'] == '1명') & (df['자녀동거여부'] == '예')
n_contradiction = contradiction_mask.sum()
df = df[~contradiction_mask].reset_index(drop=True)
print(f'[데이터 정제] 모순 응답(가구원수=1명 & 자녀동거여부=예) {n_contradiction}건 '
      f'({n_contradiction/n_before*100:.2f}%) 제거 → {n_before} -> {len(df)}')

# ── A-2. 결측치 처리 (원본 동일 로직, 모순 제거 이후 수행) ─────────────
df['가구원수'] = df.groupby(['연령', '자녀동거여부'])['가구원수'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
)
if df['가구원수'].isnull().any():
    df['가구원수'] = df['가구원수'].fillna(df['가구원수'].mode().iloc[0])

df['가구월평균소득_USD구간'] = df.groupby('직업')['가구월평균소득_USD구간'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
)
if df['가구월평균소득_USD구간'].isnull().any():
    df['가구월평균소득_USD구간'] = df['가구월평균소득_USD구간'].fillna(df['가구월평균소득_USD구간'].mode().iloc[0])

# ── A-3. '모르겠다' 분리 ──────────────────────────────────────────────
df_clean = df[df['신규OTT등장시행동'] != '모르겠다'].copy().reset_index(drop=True)
df_dontknow = df[df['신규OTT등장시행동'] == '모르겠다'].copy().reset_index(drop=True)
print(f'전체: {len(df)} / 분석대상(모르겠다 제외): {len(df_clean)} / 모르겠다(최종예측대상): {len(df_dontknow)}')

# ── A-4. [수정3] 개방형 구간 대푯값 — 직전 구간과 동일 폭 가정, 필요시 민감도 확인용 함수 제공
TIME_MIDPOINT_MAP = {
    '30분 미만': 0.25, '30분~1시간 미만': 0.75, '1시간~2시간': 1.5, '2시간~3시간 미만': 2.5,
    '3시간~4시간 미만': 3.5, '4시간~5시간 미만': 4.5, '5시간~6시간': 5.5, '6시간 이상': 6.5,
}


def sensitivity_check_time_midpoint(alt_top_value):
    """'6시간 이상' 대푯값을 alt_top_value로 바꿨을 때 주간총이용시간 평균이 얼마나
    달라지는지 확인하는 민감도 체크. 값 자체를 바꾸는 함수가 아니라 참고용 진단 함수."""
    base = df_clean['하루평균이용시간(주중)'].map(TIME_MIDPOINT_MAP)
    alt_map = dict(TIME_MIDPOINT_MAP)
    alt_map['6시간 이상'] = alt_top_value
    alt = df_clean['하루평균이용시간(주중)'].map(alt_map)
    pct_top = (df_clean['하루평균이용시간(주중)'] == '6시간 이상').mean() * 100
    print(f"[민감도체크] '6시간 이상' 응답 비중: {pct_top:.1f}% / "
          f"기존(6.5) 평균={base.mean():.3f} vs 대안({alt_top_value}) 평균={alt.mean():.3f} "
          f"(차이 {alt.mean()-base.mean():+.3f}시간)")


sensitivity_check_time_midpoint(8.0)  # 예: 상단 개방구간을 더 넓게(6~10시간, 중앙값8) 가정했을 때 영향 확인

# [데이터 정제] 모순 응답(가구원수=1명 & 자녀동거여부=예) 116건 (0.69%) 제거 → 16743 -> 16627
# 전체: 16627 / 분석대상(모르겠다 제외): 14750 / 모르겠다(최종예측대상): 1877
# [민감도체크] '6시간 이상' 응답 비중: 12.7% / 기존(6.5) 평균=3.007 vs 대안(8.0) 평균=3.197 (차이 +0.190시간)

# ══════════════════════════════════════════════════════════════════════════
# PART B. [수정1] 선험적 세그멘테이션(A Priori Segmentation) — 완전요인설계
#          (엔트로피 언급 없음 — 확률적 적합도 개념이 아니라 규칙 매핑임을 명시)
# ══════════════════════════════════════════════════════════════════════════

df_clean['전환의향_이진'] = df_clean['신규OTT등장시행동'].apply(lambda x: 1 if x in ['추가구독', '교체구독'] else 0)
df_clean['해지경험_이진'] = df_clean['해지경험유무'].apply(lambda x: 1 if x == '예' else 0)
df_clean['피로도_이진'] = df_clean['OTT개수에대한생각'].apply(lambda x: 1 if x in ['많다', '매우많다'] else 0)

# ── B-1. [SEG_2VAR] 전환의향 x 해지경험 — 2x2 매트릭스 (4종) ────────────
SEG_2VAR_LABELS = {
    (1, 0): ('SEG2_A', '성장/충성 유저'),      # 전환의향 있음 + 해지경험 없음
    (1, 1): ('SEG2_B', '활성 스위처'),         # 전환의향 있음 + 해지경험 있음
    (0, 0): ('SEG2_C', '안정적 정착 유저'),    # 전환의향 없음 + 해지경험 없음
    (0, 1): ('SEG2_D', '이탈 후 관망 유저'),   # 전환의향 없음 + 해지경험 있음
}
df_clean['Segment_2var'] = df_clean.apply(
    lambda r: SEG_2VAR_LABELS[(r['전환의향_이진'], r['해지경험_이진'])][0], axis=1)

print('\n=== [SEG_2VAR] 전환의향 x 해지경험 — 2x2 매트릭스 분포 ===')
for code, (c, label) in SEG_2VAR_LABELS.items():
    pct = (df_clean['Segment_2var'] == c).mean() * 100
    print(f'  {c} ({label}): {pct:.1f}%')

# ── B-2. [SEG_3VAR] 전환의향 x 해지경험 x 피로도 — 2x2x2 완전요인설계 (8종) ──
#    ※ if-elif 우선순위 없이 세 변수를 모두 대등하게 반영. 어떤 변수도 다른 두
#      변수의 값을 "무시"하게 만들지 않는다 — 8개 조합이 각각 독립적인 세그먼트.
SEG_3VAR_LABELS = {
    (1, 0, 0): ('SEG3_A', '성장/충성-저피로'),
    (1, 0, 1): ('SEG3_B', '성장/충성-고피로'),
    (1, 1, 0): ('SEG3_C', '활성스위처-저피로'),
    (1, 1, 1): ('SEG3_D', '활성스위처-고피로(구독피로 헤비)'),
    (0, 0, 0): ('SEG3_E', '안정정착-저피로'),
    (0, 0, 1): ('SEG3_F', '안정정착-고피로'),
    (0, 1, 0): ('SEG3_G', '이탈후관망-저피로'),
    (0, 1, 1): ('SEG3_H', '이탈후관망-고피로'),
}
df_clean['Segment_3var'] = df_clean.apply(
    lambda r: SEG_3VAR_LABELS[(r['전환의향_이진'], r['해지경험_이진'], r['피로도_이진'])][0], axis=1)

print('\n=== [SEG_3VAR] 전환의향 x 해지경험 x 피로도 — 2x2x2 완전요인설계 분포 ===')
for code, (c, label) in SEG_3VAR_LABELS.items():
    pct = (df_clean['Segment_3var'] == c).mean() * 100
    print(f'  {c} ({label}): {pct:.1f}%')

# 실무 하한선(권장 5%) 대비 소규모 세그먼트 경고
min_pct_3var = df_clean['Segment_3var'].value_counts(normalize=True).min() * 100
if min_pct_3var < 5.0:
    print(f'\n⚠ [SEG_3VAR] 최소 세그먼트 비중이 {min_pct_3var:.1f}%로 실무 권장 하한(5%) 미만입니다.'
          f' 표본이 충분히 크면(수천 건 단위) 분류모델 학습 자체는 가능하지만, 마케팅 실행'
          f' 관점에서는 소규모 세그먼트의 대표성/타겟팅 효율을 별도로 검토하세요.')

# ══════════════════════════════════════════════════════════════════════════
# 아래 SEGMENT_MODE를 바꿔서 어느 세그멘테이션으로 분류분석을 돌릴지 선택
# ══════════════════════════════════════════════════════════════════════════

SEGMENT_MODE = '2var'  # '2var' 또는 '3var' 중 선택 (하단 채팅 답변의 추천 근거 참고)

if SEGMENT_MODE == '2var':
    TARGET_COL = 'Segment_2var'
    SEGMENT_LABELS = {c: label for c, label in SEG_2VAR_LABELS.values()}
    # 2var 모드에서는 피로도가 라벨 생성에 쓰이지 않았으므로 독립변수(X)에 그대로 남겨
    # 예측력 있는 feature로 활용한다.
    SOURCE_COLS_TO_EXCLUDE = ['신규OTT등장시행동', '해지경험유무']
else:
    TARGET_COL = 'Segment_3var'
    SEGMENT_LABELS = {c: label for c, label in SEG_3VAR_LABELS.values()}
    # 3var 모드는 피로도까지 라벨 생성에 썼으므로 X에서 반드시 제외(순환 방지)
    SOURCE_COLS_TO_EXCLUDE = ['신규OTT등장시행동', '해지경험유무', 'OTT개수에대한생각']

print(f'\n[선택된 세그멘테이션] SEGMENT_MODE = {SEGMENT_MODE!r} -> TARGET_COL = {TARGET_COL!r}')

# === [SEG_2VAR] 전환의향 x 해지경험 — 2x2 매트릭스 분포 ===
#   SEG2_A (성장/충성 유저): 35.1%
#   SEG2_B (활성 스위처): 47.3%
#   SEG2_C (안정적 정착 유저): 9.7%
#   SEG2_D (이탈 후 관망 유저): 7.9%

# === [SEG_3VAR] 전환의향 x 해지경험 x 피로도 — 2x2x2 완전요인설계 분포 ===
#   SEG3_A (성장/충성-저피로): 25.7%
#   SEG3_B (성장/충성-고피로): 9.5%
#   SEG3_C (활성스위처-저피로): 28.7%
#   SEG3_D (활성스위처-고피로(구독피로 헤비)): 18.6%
#   SEG3_E (안정정착-저피로): 7.5%
#   SEG3_F (안정정착-고피로): 2.2%
#   SEG3_G (이탈후관망-저피로): 5.2%
#   SEG3_H (이탈후관망-고피로): 2.7%

# ⚠ [SEG_3VAR] 최소 세그먼트 비중이 2.2%로 실무 권장 하한(5%) 미만입니다. 표본이 충분히 크면(수천 건 단위) 분류모델 학습 자체는 가능하지만, 마케팅 실행 관점에서는 소규모 세그먼트의 대표성/타겟팅 효율을 별도로 검토하세요.

# [선택된 세그멘테이션] SEGMENT_MODE = '2var' -> TARGET_COL = 'Segment_2var'

# ══════════════════════════════════════════════════════════════════════════
# PART C. 독립변수(X) 구성 — 라벨 생성에 쓴 원문항만 배제 (순서형 정수 인코딩 + 명목형 원-핫)
# ══════════════════════════════════════════════════════════════════════════

# 순서형
ORDINAL_MAPS = {
    '연령': ['15-19', '20-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54'],
    '가구원수': ['1명', '2명', '3명', '4명', '5명 이상'],
    '가구월평균소득_USD구간': ['USD 3,000미만', 'USD 3,000-4,999', 'USD 5,000-7,999',
                        'USD 8,000-11,999', 'USD 12,000-19,999', 'USD 20,000이상'],
    'OTT월지불금액_USD구간': ['USD 5미만', 'USD 5-9', 'USD 10-14', 'USD 15-19', 'USD 20-29', 'USD 30이상'],
    'OTT이용빈도': ['그외', '주1-2일', '주3-4일', '주5-6일', '매일'],
    '하루평균이용시간(주중)': ['30분 미만', '30분~1시간 미만', '1시간~2시간', '2시간~3시간 미만',
                        '3시간~4시간 미만', '4시간~5시간 미만', '5시간~6시간', '6시간 이상'],
    '하루평균이용시간(주말)': ['30분 미만', '30분~1시간 미만', '1시간~2시간', '2시간~3시간 미만',
                        '3시간~4시간 미만', '4시간~5시간 미만', '5시간~6시간', '6시간 이상'],
    'OTT개수에대한생각': ['매우적다', '적다', '적당하다', '많다', '매우많다'],
}
# 명목형
NOMINAL_COLS_FULL = ['국가명', '성별', '직업', '자녀동거여부', '이용장소(주중)', '이용장소(주말)',
                     '주이용기기(OTT한정)', '동반시청']

# SOURCE_COLS_TO_EXCLUDE에 포함된 컬럼은 순서형/명목형 목록에서 제외
ORDINAL_COLS = [c for c in ORDINAL_MAPS if c not in SOURCE_COLS_TO_EXCLUDE]
NOMINAL_COLS = [c for c in NOMINAL_COLS_FULL if c not in SOURCE_COLS_TO_EXCLUDE]
FEATURE_COLS = ORDINAL_COLS + NOMINAL_COLS

print(f'[분류분석] 독립변수 {len(FEATURE_COLS)}개 (순서형 {len(ORDINAL_COLS)} + 명목형 {len(NOMINAL_COLS)})')
print('  순서형:', ORDINAL_COLS)
print('  명목형:', NOMINAL_COLS)

combined = pd.concat([
    df_clean[FEATURE_COLS + [TARGET_COL, 'id']].assign(_is_dontknow=0).rename(columns={TARGET_COL: 'Segment'}),
    df_dontknow[FEATURE_COLS].assign(Segment=np.nan, _is_dontknow=1,
                                      id=df_dontknow['id'] if 'id' in df_dontknow.columns else np.nan)
], axis=0, ignore_index=True)

feature_raw = combined[FEATURE_COLS].copy()
for col in ORDINAL_COLS:
    order = ORDINAL_MAPS[col]
    mapping = {cat: i for i, cat in enumerate(order)}
    missing_cats = set(feature_raw[col].dropna().unique()) - set(mapping.keys())
    if missing_cats:
        raise ValueError(f'{col}: 매핑에 없는 카테고리 발견 -> {missing_cats}')
    feature_raw[col] = feature_raw[col].map(mapping).astype(int)

feature_encoded = pd.get_dummies(feature_raw, columns=NOMINAL_COLS, prefix=NOMINAL_COLS)
onehot_cols = [c for c in feature_encoded.columns if c not in ORDINAL_COLS]
feature_encoded[onehot_cols] = feature_encoded[onehot_cols].astype(int)
feature_cols_final = feature_encoded.columns.tolist()

is_dontknow = combined['_is_dontknow'].values.astype(bool)
X = feature_encoded.loc[~is_dontknow].reset_index(drop=True)
y_raw = combined.loc[~is_dontknow, 'Segment'].reset_index(drop=True)
seg_code_to_int = {c: i for i, c in enumerate(sorted(y_raw.unique()))}
int_to_seg_code = {i: c for c, i in seg_code_to_int.items()}
y = y_raw.map(seg_code_to_int)
X_dontknow = feature_encoded.loc[is_dontknow].reset_index(drop=True)
dontknow_id = combined.loc[is_dontknow, 'id'].reset_index(drop=True) if 'id' in combined.columns else None

print('\n[분류분석] 최종 feature 개수 (순서형+원-핫):', len(feature_cols_final))
print('학습 데이터 shape:', X.shape, ' / 모르겠다 데이터 shape:', X_dontknow.shape)
print('세그먼트 코드 매핑:', {i: f'{c}({SEGMENT_LABELS[c]})' for c, i in seg_code_to_int.items()})

# [분류분석] 독립변수 16개 (순서형 8 + 명목형 8)
#   순서형: ['연령', '가구원수', '가구월평균소득_USD구간', 'OTT월지불금액_USD구간', 'OTT이용빈도', '하루평균이용시간(주중)', '하루평균이용시간(주말)', 'OTT개수에대한생각']
#   명목형: ['국가명', '성별', '직업', '자녀동거여부', '이용장소(주중)', '이용장소(주말)', '주이용기기(OTT한정)', '동반시청']

# [분류분석] 최종 feature 개수 (순서형+원-핫): 56
# 학습 데이터 shape: (14750, 56)  / 모르겠다 데이터 shape: (1877, 56)
# 세그먼트 코드 매핑: {0: 'SEG2_A(성장/충성 유저)', 1: 'SEG2_B(활성 스위처)', 2: 'SEG2_C(안정적 정착 유저)', 3: 'SEG2_D(이탈 후 관망 유저)'}

# ══════════════════════════════════════════════════════════════════════════
# PART D. Train/Test 분할 + 8개 트리모델 GridSearchCV(cv=3) 튜닝
# ══════════════════════════════════════════════════════════════════════════

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (f1_score, classification_report, confusion_matrix,
                              cohen_kappa_score, ConfusionMatrixDisplay)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier, AdaBoostClassifier)

train_x, test_x, train_y, test_y = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

results = {}


def report_train_test(name, model, tag='', fit_first=True):
    if fit_first:
        model.fit(train_x, train_y)
    pred_train = model.predict(train_x)
    pred_test = model.predict(test_x)
    f1_train = f1_score(train_y, pred_train, average='macro')
    f1_test = f1_score(test_y, pred_test, average='macro')
    print(f'\n[{name}{tag}] train macro F1: {f1_train:.4f} / test macro F1: {f1_test:.4f} '
          f'/ gap(과적합): {f1_train - f1_test:.4f}')
    return f1_train, f1_test


# ── D-1. DecisionTree ───────────────────────────────────────────────────
report_train_test('DT', DecisionTreeClassifier(random_state=42), tag='(튜닝 전)')
dt_params = {'max_depth': [3, 5, 7, 10, None], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 3, 5]}
grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_dt.fit(train_x, train_y)
print('DT best params:', grid_dt.best_params_)
_, f1_test_dt = report_train_test('DT', grid_dt.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['DT'] = (grid_dt.best_estimator_, f1_test_dt)

# ── D-2. RandomForest ────────────────────────────────────────────────────
report_train_test('RF', RandomForestClassifier(random_state=42), tag='(튜닝 전)')
rf_params = {'n_estimators': [100, 200, 300], 'max_depth': [3, 5, 7, None],
             'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 3, 5], 'max_features': ['sqrt', 'log2']}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_rf.fit(train_x, train_y)
print('RF best params:', grid_rf.best_params_)
_, f1_test_rf = report_train_test('RF', grid_rf.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['RF'] = (grid_rf.best_estimator_, f1_test_rf)

# ── D-3. GradientBoosting ────────────────────────────────────────────────
report_train_test('GB', GradientBoostingClassifier(random_state=42), tag='(튜닝 전)')
gb_params = {'n_estimators': [100, 200, 300], 'learning_rate': [0.01, 0.05, 0.1],
             'max_depth': [2, 3, 4], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 3, 5]}
grid_gb = GridSearchCV(GradientBoostingClassifier(random_state=42), gb_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_gb.fit(train_x, train_y)
print('GB best params:', grid_gb.best_params_)
_, f1_test_gb = report_train_test('GB', grid_gb.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['GB'] = (grid_gb.best_estimator_, f1_test_gb)

# ── D-4. ExtraTrees ──────────────────────────────────────────────────────
report_train_test('ET', ExtraTreesClassifier(random_state=42), tag='(튜닝 전)')
et_params = {'n_estimators': [100, 200, 300], 'max_depth': [3, 5, 7, None],
             'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 3, 5], 'max_features': ['sqrt', 'log2']}
grid_et = GridSearchCV(ExtraTreesClassifier(random_state=42), et_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_et.fit(train_x, train_y)
print('ET best params:', grid_et.best_params_)
_, f1_test_et = report_train_test('ET', grid_et.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['ET'] = (grid_et.best_estimator_, f1_test_et)

# ── D-5. AdaBoost ────────────────────────────────────────────────────────
report_train_test('AdaBoost', AdaBoostClassifier(random_state=42), tag='(튜닝 전)')
ada_params = {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.05, 0.1, 1.0]}
grid_ada = GridSearchCV(AdaBoostClassifier(random_state=42), ada_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_ada.fit(train_x, train_y)
print('AdaBoost best params:', grid_ada.best_params_)
_, f1_test_ada = report_train_test('AdaBoost', grid_ada.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['AdaBoost'] = (grid_ada.best_estimator_, f1_test_ada)

# ── D-6. XGBoost ─────────────────────────────────────────────────────────
import xgboost as xgb

report_train_test('XGBoost', xgb.XGBClassifier(random_state=42, eval_metric='mlogloss'), tag='(튜닝 전)')
xgb_params = {'n_estimators': [100, 200, 300], 'max_depth': [3, 5, 7],
              'learning_rate': [0.01, 0.05, 0.1], 'subsample': [0.8, 1.0]}
grid_xgb = GridSearchCV(xgb.XGBClassifier(random_state=42, eval_metric='mlogloss'), xgb_params,
                         cv=3, scoring='f1_macro', n_jobs=-1)
grid_xgb.fit(train_x, train_y)
print('XGBoost best params:', grid_xgb.best_params_)
_, f1_test_xgb = report_train_test('XGBoost', grid_xgb.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['XGBoost'] = (grid_xgb.best_estimator_, f1_test_xgb)

# ── D-7. LightGBM ────────────────────────────────────────────────────────
import lightgbm as lgb

report_train_test('LightGBM', lgb.LGBMClassifier(random_state=42, verbose=-1), tag='(튜닝 전)')
lgb_params = {'n_estimators': [100, 200, 300], 'max_depth': [3, 5, 7, -1],
              'learning_rate': [0.01, 0.05, 0.1], 'num_leaves': [15, 31, 63]}
grid_lgb = GridSearchCV(lgb.LGBMClassifier(random_state=42, verbose=-1), lgb_params,
                         cv=3, scoring='f1_macro', n_jobs=-1)
grid_lgb.fit(train_x, train_y)
print('LightGBM best params:', grid_lgb.best_params_)
_, f1_test_lgb = report_train_test('LightGBM', grid_lgb.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['LightGBM'] = (grid_lgb.best_estimator_, f1_test_lgb)

# ── D-8. CatBoost ────────────────────────────────────────────────────────
from catboost import CatBoostClassifier

report_train_test('CatBoost', CatBoostClassifier(random_state=42, verbose=0), tag='(튜닝 전)')
cat_params = {'iterations': [100, 200, 300], 'depth': [4, 6, 8], 'learning_rate': [0.01, 0.05, 0.1]}
grid_cat = GridSearchCV(CatBoostClassifier(random_state=42, verbose=0), cat_params,
                         cv=3, scoring='f1_macro', n_jobs=-1)
grid_cat.fit(train_x, train_y)
print('CatBoost best params:', grid_cat.best_params_)
_, f1_test_cat = report_train_test('CatBoost', grid_cat.best_estimator_, tag='(튜닝 후)', fit_first=False)
results['CatBoost'] = (grid_cat.best_estimator_, f1_test_cat)

grid_objects = {'DT': grid_dt, 'RF': grid_rf, 'GB': grid_gb, 'ET': grid_et,
                'AdaBoost': grid_ada, 'XGBoost': grid_xgb, 'LightGBM': grid_lgb, 'CatBoost': grid_cat}

# ══════════════════════════════════════════════════════════════════════════
# PART E. 8개 모델 종합 비교 (train/test macro F1, gap, Kappa) → 사람이 최종 선정
# ══════════════════════════════════════════════════════════════════════════

label_names = [f'{int_to_seg_code[i]}({SEGMENT_LABELS[int_to_seg_code[i]]})' for i in sorted(y.unique())]

summary_rows = []
for name, (model, _) in results.items():
    pred_train = model.predict(train_x)
    pred_test = model.predict(test_x)
    f1_train = f1_score(train_y, pred_train, average='macro')
    f1_test = f1_score(test_y, pred_test, average='macro')
    kappa_i = cohen_kappa_score(test_y, pred_test)
    summary_rows.append({'model': name, 'train_macro_f1': f1_train, 'test_macro_f1': f1_test,
                          'gap(과적합)': f1_train - f1_test, 'kappa': kappa_i})

summary_df = pd.DataFrame(summary_rows).set_index('model').sort_values('test_macro_f1', ascending=False)
print('\n===== [PART E] 8개 모델 종합 비교 =====')
print(summary_df.round(4))

for name, (model, _) in results.items():
    pred_test = model.predict(test_x)
    print(f'\n--- {name} ---')
    print(classification_report(test_y, pred_test, target_names=label_names))
    print('Confusion Matrix:\n', confusion_matrix(test_y, pred_test))

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, (name, (model, _)) in zip(axes.flatten(), results.items()):
    pred_test = model.predict(test_x)
    cm_i = confusion_matrix(test_y, pred_test)
    ConfusionMatrixDisplay(confusion_matrix=cm_i, display_labels=sorted(y.unique())).plot(
        ax=ax, cmap='Blues', values_format='d', colorbar=False)
    ax.set_title(name, fontsize=11)
plt.tight_layout()
plt.savefig('segment_all_models_confusion_matrix.png', dpi=120)
plt.show()

print('\n[PART E] 위 종합 비교표·리포트·Confusion Matrix를 보고, 아래 PART F에서')
print('  BEST_MODEL_NAME 변수에 최종 선정할 모델명을 직접 지정하세요.')
print('  선택 가능한 모델명:', list(results.keys()))

# [DT(튜닝 전)] train macro F1: 0.9991 / test macro F1: 0.4054 / gap(과적합): 0.5937
# DT best params: {'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2}

# [DT(튜닝 후)] train macro F1: 0.9991 / test macro F1: 0.4054 / gap(과적합): 0.5937

# [RF(튜닝 전)] train macro F1: 0.9991 / test macro F1: 0.4394 / gap(과적합): 0.5597
# RF best params: {'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 300}

# [RF(튜닝 후)] train macro F1: 0.9991 / test macro F1: 0.4395 / gap(과적합): 0.5596

# [GB(튜닝 전)] train macro F1: 0.3530 / test macro F1: 0.3289 / gap(과적합): 0.0241
# GB best params: {'learning_rate': 0.1, 'max_depth': 4, 'min_samples_leaf': 1, 'min_samples_split': 5, 'n_estimators': 300}

# [GB(튜닝 후)] train macro F1: 0.5798 / test macro F1: 0.3829 / gap(과적합): 0.1969

# [ET(튜닝 전)] train macro F1: 0.9991 / test macro F1: 0.4388 / gap(과적합): 0.5602
# ET best params: {'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 100}

# [ET(튜닝 후)] train macro F1: 0.9991 / test macro F1: 0.4388 / gap(과적합): 0.5602

# [AdaBoost(튜닝 전)] train macro F1: 0.2729 / test macro F1: 0.2803 / gap(과적합): -0.0074
# AdaBoost best params: {'learning_rate': 1.0, 'n_estimators': 200}

# [AdaBoost(튜닝 후)] train macro F1: 0.2852 / test macro F1: 0.2983 / gap(과적합): -0.0131

# [XGBoost(튜닝 전)] train macro F1: 0.7558 / test macro F1: 0.4174 / gap(과적합): 0.3384
# XGBoost best params: {'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 300, 'subsample': 0.8}

# [XGBoost(튜닝 후)] train macro F1: 0.9158 / test macro F1: 0.4408 / gap(과적합): 0.4750

# [LightGBM(튜닝 전)] train macro F1: 0.5376 / test macro F1: 0.3874 / gap(과적합): 0.1502
# LightGBM best params: {'learning_rate': 0.1, 'max_depth': -1, 'n_estimators': 200, 'num_leaves': 63}

# [LightGBM(튜닝 후)] train macro F1: 0.9127 / test macro F1: 0.4431 / gap(과적합): 0.4696

# [CatBoost(튜닝 전)] train macro F1: 0.7325 / test macro F1: 0.3982 / gap(과적합): 0.3343
# CatBoost best params: {'depth': 8, 'iterations': 300, 'learning_rate': 0.1}

# [CatBoost(튜닝 후)] train macro F1: 0.6995 / test macro F1: 0.4049 / gap(과적합): 0.2946

# ===== [PART E] 8개 모델 종합 비교 =====
#           train_macro_f1  test_macro_f1  gap(과적합)   kappa
# model                                                    
# LightGBM          0.9127         0.4431    0.4696  0.3067
# XGBoost           0.9158         0.4408    0.4750  0.2906
# RF                0.9991         0.4395    0.5596  0.2985
# ET                0.9991         0.4388    0.5602  0.2906
# DT                0.9991         0.4054    0.5937  0.2230
# CatBoost          0.6995         0.4049    0.2946  0.2741
# GB                0.5798         0.3829    0.1969  0.2366
# AdaBoost          0.2852         0.2983   -0.0131  0.1888

# --- DT ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.50      0.53      0.52      1036
#     SEG2_B(활성 스위처)       0.60      0.56      0.58      1395
#  SEG2_C(안정적 정착 유저)       0.29      0.32      0.31       286
# SEG2_D(이탈 후 관망 유저)       0.22      0.21      0.22       233

#           accuracy                           0.50      2950
#          macro avg       0.40      0.41      0.41      2950
#       weighted avg       0.50      0.50      0.50      2950

# Confusion Matrix:
#  [[551 343  89  53]
#  [396 785 108 106]
#  [ 85  93  92  16]
#  [ 62  97  24  50]]

# --- RF ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.57      0.54      0.55      1036
#     SEG2_B(활성 스위처)       0.59      0.79      0.68      1395
#  SEG2_C(안정적 정착 유저)       0.68      0.21      0.32       286
# SEG2_D(이탈 후 관망 유저)       0.74      0.12      0.21       233

#           accuracy                           0.59      2950
#          macro avg       0.65      0.41      0.44      2950
#       weighted avg       0.61      0.59      0.56      2950

# Confusion Matrix:
#  [[ 558  462   12    4]
#  [ 282 1096   13    4]
#  [  97  127   60    2]
#  [  41  161    3   28]]

# --- GB ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.53      0.50      0.51      1036
#     SEG2_B(활성 스위처)       0.57      0.74      0.65      1395
#  SEG2_C(안정적 정착 유저)       0.47      0.20      0.28       286
# SEG2_D(이탈 후 관망 유저)       0.30      0.06      0.09       233

#           accuracy                           0.55      2950
#          macro avg       0.47      0.37      0.38      2950
#       weighted avg       0.53      0.55      0.52      2950

# Confusion Matrix:
#  [[ 519  478   28   11]
#  [ 316 1036   26   17]
#  [ 100  127   56    3]
#  [  47  163   10   13]]

# --- ET ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.56      0.56      0.56      1036
#     SEG2_B(활성 스위처)       0.60      0.74      0.66      1395
#  SEG2_C(안정적 정착 유저)       0.53      0.23      0.32       286
# SEG2_D(이탈 후 관망 유저)       0.49      0.14      0.22       233

#           accuracy                           0.58      2950
#          macro avg       0.54      0.42      0.44      2950
#       weighted avg       0.57      0.58      0.56      2950

# Confusion Matrix:
#  [[ 575  423   26   12]
#  [ 321 1033   25   16]
#  [  99  115   65    7]
#  [  40  154    6   33]]

# --- AdaBoost ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.52      0.43      0.47      1036
#     SEG2_B(활성 스위처)       0.55      0.82      0.66      1395
#  SEG2_C(안정적 정착 유저)       0.45      0.03      0.06       286
# SEG2_D(이탈 후 관망 유저)       0.00      0.00      0.00       233

#           accuracy                           0.54      2950
#          macro avg       0.38      0.32      0.30      2950
#       weighted avg       0.49      0.54      0.48      2950

# Confusion Matrix:
#  [[ 441  593    2    0]
#  [ 243 1147    5    0]
#  [ 117  159   10    0]
#  [  48  180    5    0]]

# --- XGBoost ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.55      0.55      0.55      1036
#     SEG2_B(활성 스위처)       0.60      0.74      0.66      1395
#  SEG2_C(안정적 정착 유저)       0.51      0.23      0.31       286
# SEG2_D(이탈 후 관망 유저)       0.52      0.15      0.23       233

#           accuracy                           0.58      2950
#          macro avg       0.55      0.42      0.44      2950
#       weighted avg       0.57      0.58      0.56      2950

# Confusion Matrix:
#  [[ 572  424   29   11]
#  [ 320 1033   24   18]
#  [  99  119   65    3]
#  [  40  148   10   35]]

# --- LightGBM ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.57      0.55      0.56      1036
#     SEG2_B(활성 스위처)       0.61      0.76      0.68      1395
#  SEG2_C(안정적 정착 유저)       0.50      0.23      0.32       286
# SEG2_D(이탈 후 관망 유저)       0.54      0.14      0.22       233

#           accuracy                           0.59      2950
#          macro avg       0.55      0.42      0.44      2950
#       weighted avg       0.58      0.59      0.57      2950

# Confusion Matrix:
#  [[ 574  421   32    9]
#  [ 291 1064   26   14]
#  [ 102  114   66    4]
#  [  43  149    9   32]]

# --- CatBoost ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.56      0.53      0.54      1036
#     SEG2_B(활성 스위처)       0.59      0.77      0.67      1395
#  SEG2_C(안정적 정착 유저)       0.54      0.19      0.28       286
# SEG2_D(이탈 후 관망 유저)       0.64      0.07      0.12       233

#           accuracy                           0.58      2950
#          macro avg       0.58      0.39      0.40      2950
#       weighted avg       0.58      0.58      0.54      2950

# Confusion Matrix:
#  [[ 552  467   15    2]
#  [ 291 1076   22    6]
#  [ 102  128   55    1]
#  [  46  162    9   16]]

# [PART E] 위 종합 비교표·리포트·Confusion Matrix를 보고, 아래 PART F에서
#   BEST_MODEL_NAME 변수에 최종 선정할 모델명을 직접 지정하세요.
#   선택 가능한 모델명: ['DT', 'RF', 'GB', 'ET', 'AdaBoost', 'XGBoost', 'LightGBM', 'CatBoost']

# ══════════════════════════════════════════════════════════════════════════
# PART F. 최종 모델 선정(수동) + 상세 리포트 + 변수중요도
# ══════════════════════════════════════════════════════════════════════════

BEST_MODEL_NAME = 'CatBoost'  # <- 선택지: 'DT','RF','GB','ET','AdaBoost','XGBoost','LightGBM','CatBoost'

if BEST_MODEL_NAME not in results:
    raise ValueError(f"'{BEST_MODEL_NAME}'은 결과에 없는 모델명입니다. 다음 중 하나로 지정하세요: {list(results.keys())}")

best_model_name = BEST_MODEL_NAME
best_model = results[best_model_name][0]
best_grid = grid_objects[best_model_name]

pred_train_final = best_model.predict(train_x)
best_pred_test = best_model.predict(test_x)
f1_train_final = f1_score(train_y, pred_train_final, average='macro')
f1_test_final = f1_score(test_y, best_pred_test, average='macro')

print(f'\n===== [PART F] 최종 선정 모델: {best_model_name} =====')
print(f'튜닝 후 best params: {best_grid.best_params_}')
print(f'train macro F1: {f1_train_final:.4f} / test macro F1: {f1_test_final:.4f} '
      f'/ gap(과적합): {f1_train_final - f1_test_final:.4f}')

cm = confusion_matrix(test_y, best_pred_test)
print('\nConfusion Matrix:\n', cm)

plt.figure(figsize=(7, 7))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
disp.plot(cmap='Blues', values_format='d')
plt.xticks(rotation=45, ha='right')
plt.title(f'{best_model_name} — Confusion Matrix (세그먼트 예측, {SEGMENT_MODE})')
plt.tight_layout()
plt.savefig('segment_best_model_confusion_matrix.png', dpi=120)
plt.show()

kappa = cohen_kappa_score(test_y, best_pred_test)
n_segments = y.nunique()
print(f"\nCohen's Kappa: {kappa:.4f}")
print(f'※ {n_segments}개 세그먼트이므로 무작위 추측 시 약 {100/n_segments:.1f}% 근처 정확도가 나올 수 있습니다.')

if hasattr(best_model, 'feature_importances_'):
    raw_importance = pd.Series(best_model.feature_importances_, index=feature_cols_final)

    def to_original_var(col):
        if col in ORDINAL_COLS:
            return col
        for nc in NOMINAL_COLS:
            if col.startswith(nc + '_'):
                return nc
        return col

    grouped_importance = raw_importance.groupby(to_original_var).sum().sort_values(ascending=False)
    print('\n===== 변수중요도 (원 변수 단위) =====')
    print(grouped_importance)

    plt.figure(figsize=(8, 6))
    grouped_importance.plot(kind='barh')
    plt.gca().invert_yaxis()
    plt.title(f'{best_model_name} 변수중요도 (원 변수 단위)')
    plt.xlabel('Importance (합산)')
    plt.tight_layout()
    plt.savefig('segment_feature_importance.png', dpi=120)
    plt.show()

# ══════════════════════════════════════════════════════════════════════════
# PART G. '모르겠다' 응답자 세그먼트 예측 및 저장
# ══════════════════════════════════════════════════════════════════════════

pred_segment_dontknow_int = best_model.predict(X_dontknow)
pred_segment_dontknow_code = pd.Series(pred_segment_dontknow_int).map(int_to_seg_code)
df_dontknow_result = pd.DataFrame({'predicted_segment_code': pred_segment_dontknow_code})
df_dontknow_result['predicted_segment_label'] = df_dontknow_result['predicted_segment_code'].map(SEGMENT_LABELS)
if dontknow_id is not None:
    df_dontknow_result.insert(0, 'id', dontknow_id)

print('\n===== "모르겠다" 고객의 예측 세그먼트 분포 =====')
print((df_dontknow_result['predicted_segment_code'].value_counts(normalize=True).sort_index() * 100).round(1))

if hasattr(best_model, 'predict_proba'):
    proba = best_model.predict_proba(X_dontknow)
    proba_cols = [f'{int_to_seg_code[i]}_prob' for i in range(proba.shape[1])]
    proba_df = pd.DataFrame(proba, columns=proba_cols)
    df_dontknow_result = pd.concat([df_dontknow_result.reset_index(drop=True), proba_df], axis=1)

df_dontknow_result.to_csv(f'dontknow_predicted_segment_{SEGMENT_MODE}.csv', index=False, encoding='utf-8-sig')
print(f'\n[최종 저장 완료] dontknow_predicted_segment_{SEGMENT_MODE}.csv')
print('\n========== 파이프라인 종료 ==========')
