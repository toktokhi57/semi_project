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

v5 변경 사항 (v4 실측 결과 반영)
    [수정5] AdaBoost가 DT와 완전히 동일한 결과를 낸 원인 진단·수정 — SAMME 조기종료로
      약한학습기가 1개로 축소된 것이 원인이었음. base 트리 depth를 그리드서치 대상에
      포함시키고, 실제 사용된 약한학습기 수를 진단·출력하도록 추가.
    [수정6] DT/RF/ET 그리드에 낮은 min_samples_leaf(1, 5) 옵션 추가 — 기존 그리드는
      10~100 사이만 탐색해서 balanced_tuned가 baseline보다 계속 나쁘게 나왔는데,
      약한 규제 옵션도 같이 넣어 그리드서치가 직접 최적점을 고르게 함.

※ pip install scikit-learn xgboost lightgbm catboost matplotlib 필요
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Malgun Gothic'   # Windows 기본 한글 폰트 (한글 깨짐 방지)
plt.rcParams['axes.unicode_minus'] = False       # 마이너스 기호 깨짐 방지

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

# ══════════════════════════════════════════════════════════════════════════
# PART C. 독립변수(X) 구성 — 라벨 생성에 쓴 원문항만 배제 (순서형 정수 인코딩 + 명목형 원-핫)
# ══════════════════════════════════════════════════════════════════════════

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
# ══════════════════════════════════════════════════════════════════════════
# PART D. Train/Test 분할
# ══════════════════════════════════════════════════════════════════════════

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (f1_score, classification_report, confusion_matrix,
                              cohen_kappa_score, ConfusionMatrixDisplay,
                              matthews_corrcoef, balanced_accuracy_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier, AdaBoostClassifier)
import matplotlib.pyplot as plt

train_x, test_x, train_y, test_y = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 불균형 대응용 sample_weight (class_weight 파라미터가 없는 모델: GB, AdaBoost, XGBoost용)
sw_train = compute_sample_weight('balanced', train_y)

label_names = [f'{int_to_seg_code[i]}({SEGMENT_LABELS[int_to_seg_code[i]]})' for i in sorted(y.unique())]
label_order = sorted(y.unique())  # 0,1,2,3 — 클래스별 지표/가중치 순서 고정용

# ══════════════════════════════════════════════════════════════════════════
# 이탈방어 목적 가중치 (세그먼트별 "놓쳤을 때의 비즈니스 리스크" 기준)
#   SEG2_D 이탈후관망(0.40) > SEG2_B 활성스위처(0.35) > SEG2_C 안정정착(0.15) > SEG2_A 성장/충성(0.10)
# 2var 세그멘테이션 기준 가중치. 3var로 바꿀 경우 이 딕셔너리를 직접 재정의해야 함.
# ══════════════════════════════════════════════════════════════════════════
BUSINESS_WEIGHTS = {'SEG2_D': 0.40, 'SEG2_B': 0.35, 'SEG2_C': 0.15, 'SEG2_A': 0.10}
if SEGMENT_MODE == '2var':
    _biz_weight_vec = [BUSINESS_WEIGHTS[int_to_seg_code[i]] for i in label_order]
else:
    _biz_weight_vec = None
    print("⚠ BUSINESS_WEIGHTS는 2var 세그먼트 기준으로만 정의돼 있습니다. "
          "3var 모드에서 가중 F1을 쓰려면 8개 세그먼트용 가중치를 새로 정의하세요.")


def business_weighted_f1(y_true, y_pred):
    """세그먼트별 F1에 비즈니스 가중치를 곱해 합산 (macro F1처럼 클래스 동일가중이 아니라
    '이탈방어'에 더 중요한 세그먼트에 더 큰 가중치를 준 버전)."""
    if _biz_weight_vec is None:
        return np.nan
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=label_order)
    return float(np.dot(per_class_f1, _biz_weight_vec))


def evaluate(name, model):
    """train/test 여러 지표를 계산해서 dict로 반환."""
    pred_train = model.predict(train_x)
    pred_test = model.predict(test_x)

    f1_train = f1_score(train_y, pred_train, average='macro')
    f1_test = f1_score(test_y, pred_test, average='macro')
    kappa = cohen_kappa_score(test_y, pred_test)
    mcc = matthews_corrcoef(test_y, pred_test)
    balanced_acc = balanced_accuracy_score(test_y, pred_test)
    biz_f1_test = business_weighted_f1(test_y, pred_test)
    biz_f1_train = business_weighted_f1(train_y, pred_train)

    roc_auc = np.nan
    if hasattr(model, 'predict_proba'):
        try:
            proba_test = model.predict_proba(test_x)
            roc_auc = roc_auc_score(test_y, proba_test, multi_class='ovr', average='macro', labels=label_order)
        except Exception as e:
            print(f'  [{name}] ROC-AUC 계산 실패: {e}')

    return {'f1_train': f1_train, 'f1_test': f1_test, 'gap': f1_train - f1_test, 'kappa': kappa,
            'mcc': mcc, 'balanced_acc': balanced_acc, 'roc_auc_ovr_macro': roc_auc,
            'biz_f1_train': biz_f1_train, 'biz_f1_test': biz_f1_test, 'pred_test': pred_test}


results = {}  # {model_name: {'baseline': {...model, metrics}, 'balanced_tuned': {...}}}

# ══════════════════════════════════════════════════════════════════════════
# 상태 1) 튜닝 전 기본상태(default 하이퍼파라미터, 불균형처리 없음)
# 상태 2) 불균형 처리(class_weight/sample_weight) + GridSearchCV 파라미터 확장 튜닝(cv=3)
# ══════════════════════════════════════════════════════════════════════════

# ── D-1. DecisionTree ───────────────────────────────────────────────────
print('\n' + '=' * 70 + '\n[DT]\n' + '=' * 70)

dt_base = DecisionTreeClassifier(random_state=42)
dt_base.fit(train_x, train_y)
m = evaluate('DT_baseline', dt_base)
print(f"[DT-기본상태] train F1: {m['f1_train']:.4f} / test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")

dt_params = {'max_depth': [3, 4, 5, 6, 8, 10], 'min_samples_leaf': [1, 5, 20, 50, 100],
             'min_samples_split': [2, 10, 40, 100]}
grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42, class_weight='balanced'),
                        dt_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_dt.fit(train_x, train_y)
m2 = evaluate('DT_balanced_tuned', grid_dt.best_estimator_)
print(f"[DT-불균형처리+튜닝] best params: {grid_dt.best_params_}")
print(f"[DT-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

results['DT'] = {'baseline': (dt_base, m), 'balanced_tuned': (grid_dt.best_estimator_, m2)}

# ── D-2. RandomForest ────────────────────────────────────────────────────
print('\n' + '=' * 70 + '\n[RF]\n' + '=' * 70)

rf_base = RandomForestClassifier(random_state=42)
rf_base.fit(train_x, train_y)
m = evaluate('RF_baseline', rf_base)
print(f"[RF-기본상태] train F1: {m['f1_train']:.4f} / test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")

rf_params = {'n_estimators': [200, 400], 'max_depth': [6, 8, 10, None],
             'min_samples_leaf': [1, 5, 10, 20, 50], 'max_features': ['sqrt', 'log2']}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced_subsample'),
                        rf_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_rf.fit(train_x, train_y)
m2 = evaluate('RF_balanced_tuned', grid_rf.best_estimator_)
print(f"[RF-불균형처리+튜닝] best params: {grid_rf.best_params_}")
print(f"[RF-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

results['RF'] = {'baseline': (rf_base, m), 'balanced_tuned': (grid_rf.best_estimator_, m2)}

# ── D-3. GradientBoosting — [제외] ──────────────────────────────────────
# sklearn GradientBoostingClassifier는 부스팅 스텝이 순차적(단일 스레드)이라
# GridSearchCV 그리드가 조금만 커져도 시간이 급격히 늘어남. 성능도 앞선 실측에서
# XGBoost/LightGBM/CatBoost보다 낮았으므로(같은 계열의 상위호환 모델이 있으므로)
# 이번 파이프라인에서는 제외. 필요시 사용하려면 grid를 n_estimators 1~2개,
# learning_rate 1~2개 정도로 크게 줄여서 돌릴 것.

# ── D-4. ExtraTrees ──────────────────────────────────────────────────────
print('\n' + '=' * 70 + '\n[ET]\n' + '=' * 70)

et_base = ExtraTreesClassifier(random_state=42)
et_base.fit(train_x, train_y)
m = evaluate('ET_baseline', et_base)
print(f"[ET-기본상태] train F1: {m['f1_train']:.4f} / test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")

et_params = {'n_estimators': [200, 400], 'max_depth': [6, 8, 10, None],
             'min_samples_leaf': [1, 5, 10, 20, 50], 'max_features': ['sqrt', 'log2']}
grid_et = GridSearchCV(ExtraTreesClassifier(random_state=42, class_weight='balanced_subsample'),
                        et_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_et.fit(train_x, train_y)
m2 = evaluate('ET_balanced_tuned', grid_et.best_estimator_)
print(f"[ET-불균형처리+튜닝] best params: {grid_et.best_params_}")
print(f"[ET-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

results['ET'] = {'baseline': (et_base, m), 'balanced_tuned': (grid_et.best_estimator_, m2)}

# ── D-5. AdaBoost ────────────────────────────────────────────────────────
print('\n' + '=' * 70 + '\n[AdaBoost]\n' + '=' * 70)

ada_base = AdaBoostClassifier(random_state=42)
ada_base.fit(train_x, train_y)
m = evaluate('AdaBoost_baseline', ada_base)
print(f"[AdaBoost-기본상태] train F1: {m['f1_train']:.4f} / test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")

# [v5 수정] 지난 라운드에서 AdaBoost가 DT와 결과가 완전히 동일하게 나온 원인 진단:
#   sklearn AdaBoostClassifier(SAMME)는 개별 약한학습기의 가중오차가 1-1/클래스수(4클래스=0.75)를
#   넘으면 그 학습기 1개만 남기고 조기종료한다. depth=3 고정 트리가 이 임계값을 넘겨버려서
#   n_estimators=100~300을 줘도 실제로는 트리 1개짜리로 축소돼 DT 결과와 우연히 같아진 것.
#   → base 트리 depth 자체를 그리드서치 대상에 넣어서(약한학습기를 더 강하게 만들어 조기종료
#     임계값을 덜 넘기게) 진짜 부스팅이 일어나는 조합을 탐색한다.
ada_base_estimator = DecisionTreeClassifier(class_weight='balanced', random_state=42)
ada_params = {'estimator__max_depth': [3, 4, 5], 'n_estimators': [100, 200, 300],
              'learning_rate': [0.05, 0.1, 0.5, 1.0]}
grid_ada = GridSearchCV(AdaBoostClassifier(estimator=ada_base_estimator, random_state=42),
                         ada_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_ada.fit(train_x, train_y)
m2 = evaluate('AdaBoost_balanced_tuned', grid_ada.best_estimator_)
print(f"[AdaBoost-불균형처리+튜닝] best params: {grid_ada.best_params_}")
print(f"[AdaBoost-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

# [v5 추가] 실제로 몇 개의 약한학습기가 살아남았는지 진단 — 1개면 조기종료로 부스팅이
# 사실상 작동하지 않은 것이므로, 이 결과를 "진짜 AdaBoost 성능"으로 해석하면 안 된다는 경고.
n_estimators_used = len(grid_ada.best_estimator_.estimators_)
n_estimators_requested = grid_ada.best_params_['n_estimators']
print(f"[AdaBoost-불균형처리+튜닝] 실제 사용된 약한학습기 수: {n_estimators_used} / 요청한 {n_estimators_requested}")
if n_estimators_used <= 1:
    print("⚠ [AdaBoost] SAMME 조기종료로 학습기가 1개로 축소됐습니다 — 이번 결과도 진짜 부스팅 "
          "효과가 아니라 트리 1개짜리 결과일 가능성이 높습니다. base 트리 depth를 더 낮추거나"
          "(약한학습기를 일부러 더 약하게), learning_rate를 더 낮춰서 재시도해볼 수 있습니다.")
elif n_estimators_used < n_estimators_requested:
    print(f"  → 요청한 {n_estimators_requested}개 중 {n_estimators_used}개까지만 학습되고 조기종료됐습니다"
          f"(1개보단 낫지만 여전히 조기종료가 발생함).")
else:
    print("  → 조기종료 없이 요청한 학습기 수를 모두 사용했습니다 — 정상적으로 부스팅이 작동한 것으로 보입니다.")

results['AdaBoost'] = {'baseline': (ada_base, m), 'balanced_tuned': (grid_ada.best_estimator_, m2)}

# ── D-6. XGBoost ─────────────────────────────────────────────────────────
import xgboost as xgb

print('\n' + '=' * 70 + '\n[XGBoost]\n' + '=' * 70)

# ※ n_jobs=1을 XGBClassifier에 고정 — XGBoost가 내부적으로도 멀티스레드를 쓰기 때문에
#   GridSearchCV(n_jobs=-1)와 동시에 쓰면 스레드 경합(oversubscription)으로 오히려 느려짐.
#   병렬화는 GridSearchCV 쪽(폴드x파라미터 조합)에 맡기는 게 보통 더 빠름.
xgb_base = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=1)
xgb_base.fit(train_x, train_y)
m = evaluate('XGBoost_baseline', xgb_base)
print(f"[XGBoost-기본상태] train F1: {m['f1_train']:.4f} / test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")

# 그리드를 대폭 축소(기존 648조합 -> 16조합)해서 실행시간을 확 줄임.
# reg_lambda/subsample/colsample_bytree는 그리드에서 빼고 합리적인 고정값으로 둠.
xgb_params = {'n_estimators': [150, 250], 'max_depth': [4, 6], 'learning_rate': [0.05, 0.1],
              'min_child_weight': [1, 5]}
grid_xgb = GridSearchCV(
    xgb.XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=1,
                       subsample=0.85, colsample_bytree=0.85, reg_lambda=5),
    xgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_xgb.fit(train_x, train_y, sample_weight=sw_train)  # XGBoost도 멀티클래스엔 class_weight가 없어 sample_weight 사용
m2 = evaluate('XGBoost_balanced_tuned', grid_xgb.best_estimator_)
print(f"[XGBoost-불균형처리+튜닝] best params: {grid_xgb.best_params_}")
print(f"[XGBoost-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

results['XGBoost'] = {'baseline': (xgb_base, m), 'balanced_tuned': (grid_xgb.best_estimator_, m2)}

# ── D-7. LightGBM ────────────────────────────────────────────────────────
import lightgbm as lgb

print('\n' + '=' * 70 + '\n[LightGBM]\n' + '=' * 70)

lgb_base = lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=1)
lgb_base.fit(train_x, train_y)
m = evaluate('LightGBM_baseline', lgb_base)
print(f"[LightGBM-기본상태] train F1: {m['f1_train']:.4f} / test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")

# 그리드 축소(기존 54조합 -> 12조합), n_jobs=1로 스레드 경합 방지
lgb_params = {'n_estimators': [200, 300], 'num_leaves': [31, 63], 'min_child_samples': [20, 50, 100]}
grid_lgb = GridSearchCV(
    lgb.LGBMClassifier(random_state=42, verbose=-1, class_weight='balanced', n_jobs=1, learning_rate=0.05),
    lgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_lgb.fit(train_x, train_y)  # LightGBM은 멀티클래스도 class_weight='balanced' 네이티브 지원
m2 = evaluate('LightGBM_balanced_tuned', grid_lgb.best_estimator_)
print(f"[LightGBM-불균형처리+튜닝] best params: {grid_lgb.best_params_}")
print(f"[LightGBM-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

results['LightGBM'] = {'baseline': (lgb_base, m), 'balanced_tuned': (grid_lgb.best_estimator_, m2)}

# ── D-8. CatBoost ────────────────────────────────────────────────────────
from catboost import CatBoostClassifier

print('\n' + '=' * 70 + '\n[CatBoost]\n' + '=' * 70)

cat_base = CatBoostClassifier(random_state=42, verbose=0, thread_count=1)
cat_base.fit(train_x, train_y)
m = evaluate('CatBoost_baseline', cat_base)
print(f"[CatBoost-기본상태] train F1: {m['f1_train']:.4f} / test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")

# 그리드 축소(기존 54조합 -> 12조합), thread_count=1로 스레드 경합 방지
cat_params = {'iterations': [200, 300], 'depth': [4, 6, 8], 'learning_rate': [0.05, 0.1]}
grid_cat = GridSearchCV(
    CatBoostClassifier(random_state=42, verbose=0, auto_class_weights='Balanced', thread_count=1, l2_leaf_reg=5),
    cat_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_cat.fit(train_x, train_y)  # CatBoost는 auto_class_weights='Balanced'로 네이티브 지원
m2 = evaluate('CatBoost_balanced_tuned', grid_cat.best_estimator_)
print(f"[CatBoost-불균형처리+튜닝] best params: {grid_cat.best_params_}")
print(f"[CatBoost-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

results['CatBoost'] = {'baseline': (cat_base, m), 'balanced_tuned': (grid_cat.best_estimator_, m2)}

# ── D-9. Soft Voting 앙상블 ────────────────────────────────────────────
# 각 모델이 잘 맞히는 세그먼트가 서로 다르다는 점(예: XGBoost는 D클래스 recall이
# 상대적으로 높고, RF는 B클래스를 잘 잡음)에 착안 — 이미 학습된 balanced_tuned
# 모델들의 predict_proba를 평균내는 경량 소프트보팅. sklearn VotingClassifier와
# 달리 개별 모델을 재학습하지 않고 그대로 재사용하므로 추가 학습비용이 거의 없다.
print('\n' + '=' * 70 + '\n[Voting Ensemble]\n' + '=' * 70)

VOTING_MEMBERS = ['RF', 'LightGBM', 'XGBoost', 'CatBoost']  # 재학습 없이 balanced_tuned 결과 재사용
print(f"[Voting] 구성 모델: {' + '.join(VOTING_MEMBERS)} (각각 balanced_tuned 상태, 재학습 없음)")


class SoftVotingEnsemble:
    """이미 학습된 모델들의 predict_proba를 단순 평균내는 소프트보팅 래퍼."""

    def __init__(self, fitted_models, names):
        self.fitted_models = fitted_models
        self.names = names

    def predict_proba(self, X):
        probas = [m.predict_proba(X) for m in self.fitted_models]
        return np.mean(probas, axis=0)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


voting_members_models = [results[name]['balanced_tuned'][0] for name in VOTING_MEMBERS]
voting_clf = SoftVotingEnsemble(voting_members_models, VOTING_MEMBERS)

m_vote = evaluate('Voting_ensemble', voting_clf)
print(f"[Voting-소프트보팅] test F1: {m_vote['f1_test']:.4f} / gap: {m_vote['gap']:.4f} "
      f"/ biz F1: {m_vote['biz_f1_test']:.4f}")

# Voting은 baseline/balanced_tuned 구분이 없는 단일 결과라, 기존 summary_df 구조(두 상태 비교)와
# 호환되도록 양쪽에 동일한 결과를 넣어둔다. PART E 비교표에서 '개선폭'은 항상 0으로 나오는 게 정상.
results['Voting'] = {'baseline': (voting_clf, m_vote), 'balanced_tuned': (voting_clf, m_vote)}

# ══════════════════════════════════════════════════════════════════════════
# PART E. 기본상태 vs 불균형처리+튜닝 — 종합 비교표
# ══════════════════════════════════════════════════════════════════════════

summary_rows = []
for name, states in results.items():
    for state_name, (model, m) in states.items():
        summary_rows.append({
            'model': name, '상태': state_name,
            'train_macro_f1': m['f1_train'], 'test_macro_f1': m['f1_test'],
            'gap(과적합)': m['gap'], 'kappa': m['kappa'], 'mcc': m['mcc'],
            'balanced_acc': m['balanced_acc'], 'roc_auc(ovr_macro)': m['roc_auc_ovr_macro'],
            'biz_weighted_f1': m['biz_f1_test'],
        })
summary_df = pd.DataFrame(summary_rows).set_index(['model', '상태'])
print('\n' + '=' * 70 + '\n[PART E] 기본상태 vs 불균형처리+튜닝 — 종합 비교\n' + '=' * 70)
print(summary_df.round(4))

# 모델별 개선폭 요약 — macro F1 기준과 이탈방어 가중 F1 기준을 나란히 비교
# (두 지표가 다른 모델을 1등으로 고르면, 그 자체가 "어떤 관점에서 어느 모델이 나은가"를 보여주는 정보)
improve_rows = []
for name, states in results.items():
    base_f1 = states['baseline'][1]['f1_test']
    tuned_f1 = states['balanced_tuned'][1]['f1_test']
    base_biz = states['baseline'][1]['biz_f1_test']
    tuned_biz = states['balanced_tuned'][1]['biz_f1_test']
    improve_rows.append({'model': name,
                          'baseline_macro_f1': base_f1, 'balanced_tuned_macro_f1': tuned_f1,
                          'macro_f1_개선폭': tuned_f1 - base_f1,
                          'baseline_biz_f1': base_biz, 'balanced_tuned_biz_f1': tuned_biz,
                          'biz_f1_개선폭': tuned_biz - base_biz})
improve_df = pd.DataFrame(improve_rows).sort_values('macro_f1_개선폭', ascending=False).set_index('model')
print('\n[모델별 개선폭 (불균형처리+튜닝 - 기본상태) — macro F1 vs 이탈방어 가중 F1]')
print(improve_df.round(4))

print('\n[참고] macro F1 1위 모델과 biz_weighted_f1 1위 모델이 다를 수 있습니다.')
print('  macro_f1 1위:', summary_df.xs('balanced_tuned', level='상태')['test_macro_f1'].idxmax())
print('  biz_weighted_f1 1위:', summary_df.xs('balanced_tuned', level='상태')['biz_weighted_f1'].idxmax())

# 불균형처리+튜닝 상태 기준 상세 리포트
for name, states in results.items():
    model, m = states['balanced_tuned']
    print(f'\n--- {name} (불균형처리+튜닝) ---')
    print(classification_report(test_y, m['pred_test'], target_names=label_names))
    print('Confusion Matrix:\n', confusion_matrix(test_y, m['pred_test']))

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, (name, states) in zip(axes.flatten(), results.items()):
    model, m = states['balanced_tuned']
    cm_i = confusion_matrix(test_y, m['pred_test'])
    ConfusionMatrixDisplay(confusion_matrix=cm_i, display_labels=label_names).plot(
        ax=ax, cmap='Blues', values_format='d', colorbar=False)
    ax.tick_params(axis='x', rotation=45)
    ax.set_title(f'{name}(불균형+튜닝)', fontsize=10)
plt.tight_layout()
plt.savefig('segment_balanced_tuned_confusion_matrix.png', dpi=120)
plt.show()

print('\n[PART E] 위 비교표를 보고 아래 PART F에서 BEST_MODEL_NAME / BEST_STATE를 직접 지정하세요.')
print('  선택 가능한 모델명:', list(results.keys()))

# [데이터 정제] 모순 응답(가구원수=1명 & 자녀동거여부=예) 116건 (0.69%) 제거 → 16743 -> 16627
# 전체: 16627 / 분석대상(모르겠다 제외): 14750 / 모르겠다(최종예측대상): 1877
# [민감도체크] '6시간 이상' 응답 비중: 12.7% / 기존(6.5) 평균=3.007 vs 대안(8.0) 평균=3.197 (차이 +0.190시간)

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
# [분류분석] 독립변수 16개 (순서형 8 + 명목형 8)
#   순서형: ['연령', '가구원수', '가구월평균소득_USD구간', 'OTT월지불금액_USD구간', 'OTT이용빈도', '하루평균이용시간(주중)', '하루평균이용시간(주말)', 'OTT개수에대한생각']
#   명목형: ['국가명', '성별', '직업', '자녀동거여부', '이용장소(주중)', '이용장소(주말)', '주이용기기(OTT한정)', '동반시청']

# [분류분석] 최종 feature 개수 (순서형+원-핫): 56
# 학습 데이터 shape: (14750, 56)  / 모르겠다 데이터 shape: (1877, 56)
# 세그먼트 코드 매핑: {0: 'SEG2_A(성장/충성 유저)', 1: 'SEG2_B(활성 스위처)', 2: 'SEG2_C(안정적 정착 유저)', 3: 'SEG2_D(이탈 후 관망 유저)'}

# ======================================================================
# [DT]
# ======================================================================
# [DT-기본상태] train F1: 0.9991 / test F1: 0.4054 / gap: 0.5937
# [DT-불균형처리+튜닝] best params: {'max_depth': 3, 'min_samples_leaf': 1, 'min_samples_split': 2}
# [DT-불균형처리+튜닝] train F1: 0.3291 / test F1: 0.3555 / gap: -0.0264

# ======================================================================
# [RF]
# ======================================================================
# [RF-기본상태] train F1: 0.9991 / test F1: 0.4394 / gap: 0.5597
# [RF-불균형처리+튜닝] best params: {'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 400}
# [RF-불균형처리+튜닝] train F1: 0.7594 / test F1: 0.4298 / gap: 0.3296

# ======================================================================
# [ET]
# ======================================================================
# [ET-기본상태] train F1: 0.9991 / test F1: 0.4388 / gap: 0.5602
# [ET-불균형처리+튜닝] best params: {'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 200}
# [ET-불균형처리+튜닝] train F1: 0.7216 / test F1: 0.4109 / gap: 0.3108

# ======================================================================
# [AdaBoost]
# ======================================================================
# [AdaBoost-기본상태] train F1: 0.2729 / test F1: 0.2803 / gap: -0.0074
# [AdaBoost-불균형처리+튜닝] best params: {'estimator__max_depth': 3, 'learning_rate': 0.05, 'n_estimators': 100}
# [AdaBoost-불균형처리+튜닝] train F1: 0.3291 / test F1: 0.3555 / gap: -0.0264
# [AdaBoost-불균형처리+튜닝] 실제 사용된 약한학습기 수: 1 / 요청한 100
# ⚠ [AdaBoost] SAMME 조기종료로 학습기가 1개로 축소됐습니다 — 이번 결과도 진짜 부스팅 효과가 아니라 트리 1개짜리 결과일 가능성이 높습니다. base 트리 depth를 더 낮추거나(약한학습기를 일부러 더 약하게), learning_rate를 더 낮춰서 재시도해볼 수 있습니다.

# ======================================================================
# [XGBoost]
# ======================================================================
# [XGBoost-기본상태] train F1: 0.7558 / test F1: 0.4174 / gap: 0.3384
# [XGBoost-불균형처리+튜닝] best params: {'learning_rate': 0.05, 'max_depth': 6, 'min_child_weight': 1, 'n_estimators': 250}
# [XGBoost-불균형처리+튜닝] train F1: 0.5934 / test F1: 0.4096 / gap: 0.1838

# ======================================================================
# [LightGBM]
# ======================================================================
# [LightGBM-기본상태] train F1: 0.5376 / test F1: 0.3874 / gap: 0.1502
# [LightGBM-불균형처리+튜닝] best params: {'min_child_samples': 20, 'n_estimators': 300, 'num_leaves': 63}
# [LightGBM-불균형처리+튜닝] train F1: 0.8319 / test F1: 0.4267 / gap: 0.4053

# ======================================================================
# [CatBoost]
# ======================================================================
# [CatBoost-기본상태] train F1: 0.7325 / test F1: 0.3982 / gap: 0.3343
# [CatBoost-불균형처리+튜닝] best params: {'depth': 8, 'iterations': 300, 'learning_rate': 0.1}
# [CatBoost-불균형처리+튜닝] train F1: 0.7447 / test F1: 0.4149 / gap: 0.3297

# ======================================================================
# [Voting Ensemble]
# ======================================================================
# [Voting] 구성 모델: RF + LightGBM + XGBoost + CatBoost (각각 balanced_tuned 상태, 재학습 없음)
# [Voting-소프트보팅] test F1: 0.4285 / gap: 0.3468 / biz F1: 0.4045

# ======================================================================
# [PART E] 기본상태 vs 불균형처리+튜닝 — 종합 비교
# ======================================================================
#                          train_macro_f1  ...  biz_weighted_f1
# model    상태                              ...                 
# DT       baseline                0.9991  ...           0.3877
#          balanced_tuned          0.3291  ...           0.3386
# RF       baseline                0.9991  ...           0.4228
#          balanced_tuned          0.7594  ...           0.4060
# ET       baseline                0.9991  ...           0.4228
#          balanced_tuned          0.7216  ...           0.3901
# AdaBoost baseline                0.2729  ...           0.2771
#          balanced_tuned          0.3291  ...           0.3386
# XGBoost  baseline                0.7558  ...           0.4005
#          balanced_tuned          0.5934  ...           0.3876
# LightGBM baseline                0.5376  ...           0.3612
#          balanced_tuned          0.8319  ...           0.4044
# CatBoost baseline                0.7325  ...           0.3765
#          balanced_tuned          0.7447  ...           0.3899
# Voting   baseline                0.7753  ...           0.4045
#          balanced_tuned          0.7753  ...           0.4045

# [16 rows x 8 columns]

# [모델별 개선폭 (불균형처리+튜닝 - 기본상태) — macro F1 vs 이탈방어 가중 F1]
#           baseline_macro_f1  ...  biz_f1_개선폭
# model                        ...            
# AdaBoost             0.2803  ...      0.0615
# LightGBM             0.3874  ...      0.0432
# CatBoost             0.3982  ...      0.0134
# Voting               0.4285  ...      0.0000
# XGBoost              0.4174  ...     -0.0129
# RF                   0.4394  ...     -0.0168
# ET                   0.4388  ...     -0.0327
# DT                   0.4054  ...     -0.0491

# [8 rows x 6 columns]

# [참고] macro F1 1위 모델과 biz_weighted_f1 1위 모델이 다를 수 있습니다.
#   macro_f1 1위: RF
#   biz_weighted_f1 1위: RF

# --- DT (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.59      0.32      0.42      1036
#     SEG2_B(활성 스위처)       0.55      0.80      0.65      1395
#  SEG2_C(안정적 정착 유저)       0.28      0.30      0.29       286
# SEG2_D(이탈 후 관망 유저)       0.15      0.04      0.06       233

#           accuracy                           0.52      2950
#          macro avg       0.39      0.36      0.36      2950
#       weighted avg       0.51      0.52      0.49      2950

# Confusion Matrix:
#  [[ 335  586  101   14]
#  [ 158 1117   86   34]
#  [  51  147   85    3]
#  [  23  170   31    9]]

# --- RF (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.57      0.49      0.53      1036
#     SEG2_B(활성 스위처)       0.63      0.61      0.62      1395
#  SEG2_C(안정적 정착 유저)       0.30      0.49      0.37       286
# SEG2_D(이탈 후 관망 유저)       0.20      0.20      0.20       233

#           accuracy                           0.52      2950
#          macro avg       0.42      0.45      0.43      2950
#       weighted avg       0.54      0.52      0.53      2950

# Confusion Matrix:
#  [[512 318 145  61]
#  [301 847 145 102]
#  [ 65  61 140  20]
#  [ 28 118  40  47]]

# --- ET (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.57      0.46      0.51      1036
#     SEG2_B(활성 스위처)       0.64      0.53      0.58      1395
#  SEG2_C(안정적 정착 유저)       0.26      0.52      0.35       286
# SEG2_D(이탈 후 관망 유저)       0.17      0.29      0.21       233

#           accuracy                           0.48      2950
#          macro avg       0.41      0.45      0.41      2950
#       weighted avg       0.54      0.48      0.50      2950

# Confusion Matrix:
#  [[472 277 175 112]
#  [280 737 197 181]
#  [ 57  45 148  36]
#  [ 23  96  47  67]]

# --- AdaBoost (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.59      0.32      0.42      1036
#     SEG2_B(활성 스위처)       0.55      0.80      0.65      1395
#  SEG2_C(안정적 정착 유저)       0.28      0.30      0.29       286
# SEG2_D(이탈 후 관망 유저)       0.15      0.04      0.06       233

#           accuracy                           0.52      2950
#          macro avg       0.39      0.36      0.36      2950
#       weighted avg       0.51      0.52      0.49      2950

# Confusion Matrix:
#  [[ 335  586  101   14]
#  [ 158 1117   86   34]
#  [  51  147   85    3]
#  [  23  170   31    9]]

# --- XGBoost (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.56      0.47      0.51      1036
#     SEG2_B(활성 스위처)       0.67      0.49      0.57      1395
#  SEG2_C(안정적 정착 유저)       0.26      0.51      0.34       286
# SEG2_D(이탈 후 관망 유저)       0.16      0.33      0.22       233

#           accuracy                           0.47      2950
#          macro avg       0.41      0.45      0.41      2950
#       weighted avg       0.55      0.47      0.50      2950

# Confusion Matrix:
#  [[491 225 189 131]
#  [303 686 178 228]
#  [ 62  32 146  46]
#  [ 27  78  51  77]]

# --- LightGBM (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.54      0.53      0.53      1036
#     SEG2_B(활성 스위처)       0.64      0.57      0.60      1395
#  SEG2_C(안정적 정착 유저)       0.31      0.41      0.35       286
# SEG2_D(이탈 후 관망 유저)       0.19      0.26      0.22       233

#           accuracy                           0.51      2950
#          macro avg       0.42      0.44      0.43      2950
#       weighted avg       0.54      0.51      0.52      2950

# Confusion Matrix:
#  [[548 288 122  78]
#  [341 792 112 150]
#  [ 84  51 116  35]
#  [ 42 106  24  61]]

# --- CatBoost (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.55      0.51      0.53      1036
#     SEG2_B(활성 스위처)       0.64      0.51      0.57      1395
#  SEG2_C(안정적 정착 유저)       0.28      0.48      0.35       286
# SEG2_D(이탈 후 관망 유저)       0.18      0.27      0.21       233

#           accuracy                           0.49      2950
#          macro avg       0.41      0.44      0.41      2950
#       weighted avg       0.53      0.49      0.50      2950

# Confusion Matrix:
#  [[526 269 158  83]
#  [337 715 165 178]
#  [ 64  46 138  38]
#  [ 36  93  40  64]]

# --- Voting (불균형처리+튜닝) ---
#                     precision    recall  f1-score   support

#   SEG2_A(성장/충성 유저)       0.56      0.51      0.53      1036
#     SEG2_B(활성 스위처)       0.65      0.56      0.60      1395
#  SEG2_C(안정적 정착 유저)       0.29      0.47      0.36       286
# SEG2_D(이탈 후 관망 유저)       0.18      0.27      0.22       233

#           accuracy                           0.51      2950
#          macro avg       0.42      0.45      0.43      2950
#       weighted avg       0.55      0.51      0.52      2950

# Confusion Matrix:
#  [[532 271 150  83]
#  [317 778 138 162]
#  [ 72  46 135  33]
#  [ 34 102  35  62]]

# [PART E] 위 비교표를 보고 아래 PART F에서 BEST_MODEL_NAME / BEST_STATE를 직접 지정하세요.
#   선택 가능한 모델명: ['DT', 'RF', 'ET', 'AdaBoost', 'XGBoost', 'LightGBM', 'CatBoost', 'Voting']

# ══════════════════════════════════════════════════════════════════════════
# PART F. 최종 모델 선정(수동) + 변수중요도
# ══════════════════════════════════════════════════════════════════════════

BEST_MODEL_NAME = 'Voting'      # <- 선택지: 'DT','RF','ET','AdaBoost','XGBoost','LightGBM','CatBoost','Voting'
# v7 추가: 'Voting'(RF+LightGBM+XGBoost+CatBoost 소프트보팅)을 기본값으로 넣었지만,
# 반드시 PART E 비교표(macro F1 / biz_weighted_f1 / gap)를 직접 보고 최종 확정하세요 —
# 앙상블이 항상 개별 모델보다 낫다는 보장은 없습니다.
BEST_STATE = 'balanced_tuned'     # <- 선택지: 'baseline' 또는 'balanced_tuned'

if BEST_MODEL_NAME not in results:
    raise ValueError(f"'{BEST_MODEL_NAME}'은 결과에 없는 모델명입니다. 다음 중 하나로 지정하세요: {list(results.keys())}")
if BEST_STATE not in results[BEST_MODEL_NAME]:
    raise ValueError(f"BEST_STATE는 'baseline' 또는 'balanced_tuned' 중 하나여야 합니다.")

best_model, best_metrics = results[BEST_MODEL_NAME][BEST_STATE]

print(f'\n===== [PART F] 최종 선정 모델: {BEST_MODEL_NAME} ({BEST_STATE}) =====')
print(f"train macro F1: {best_metrics['f1_train']:.4f} / test macro F1: {best_metrics['f1_test']:.4f} "
      f"/ gap(과적합): {best_metrics['gap']:.4f} / kappa: {best_metrics['kappa']:.4f}")

cm = confusion_matrix(test_y, best_metrics['pred_test'])
print('\nConfusion Matrix:\n', cm)

plt.figure(figsize=(7, 7))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
disp.plot(cmap='Blues', values_format='d')
plt.xticks(rotation=45, ha='right')
plt.title(f'{BEST_MODEL_NAME}({BEST_STATE}) — Confusion Matrix ({SEGMENT_MODE})')
plt.tight_layout()
plt.savefig('segment_best_model_confusion_matrix.png', dpi=120)
plt.show()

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
    plt.title(f'{BEST_MODEL_NAME}({BEST_STATE}) 변수중요도 (원 변수 단위)')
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
