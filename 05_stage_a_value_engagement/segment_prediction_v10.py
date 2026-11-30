# -*- coding: utf-8 -*-
"""
OTT 고객 세그먼테이션 v8 — [방향전환] 가치/참여도 기반 세그멘테이션 (결제금액 x 이용시간)

v7까지는 '전환의향 x 해지경험'(이탈방어 목적) 세그먼트를 썼으나, 전체 18개 변수의
쌍별 Cramér's V/Kruskal-Wallis 연관강도를 통계적으로 전수조사한 결과, 이 두 변수는
나머지 변수 대비 평균 연관강도가 0.08 내외로 18개 중 최하위권(10위/12위)임을 확인함.
반면 'OTT월지불금액(결제금액) x 하루평균이용시간(이용강도)'로 만든 세그먼트는:
  - 나머지 변수 대비 연관강도가 유의미하게 높고(예: 국가명과의 연관 0.189 -> 0.357)
  - 클래스 균형도 훨씬 좋음(최소 세그먼트 비중 7.9% -> 17.9%)
는 게 확인되어, 이번 버전에서 세그멘테이션 기준 자체를 이쪽으로 전환함.

v7 대비 구조 변경 사항
    [변경1] 타겟 변수: 전환의향x해지경험(4종, 이탈방어 프레임) -> 결제금액x이용시간(4종,
      가치/참여도 프레임: 파워유저/가격민감-이탈위험/업셀후보/저관여)로 교체.
    [변경2] '모르겠다' 분리 로직 제거 — 새 타겟(결제금액/이용시간)은 응답자 전원이
      실측값을 갖고 있어, 예측이 필요한 '미지의 그룹' 자체가 존재하지 않음. 따라서
      모순 제거 후 전체 인원을 그대로 학습/평가에 사용.
    [변경3] 독립변수(X)에 3대행동 변수(신규OTT등장시행동/해지경험유무/OTT개수에대한생각)를
      전부 포함 — 이번 타겟 생성에 쓰이지 않았으므로 순환참조 없이 피처로 활용 가능
      (v7보다 오히려 피처가 3개 더 풍부해짐).
    [변경4] BUSINESS_WEIGHTS를 가치/참여도 목적에 맞게 재정의(ALT_B > ALT_C > ALT_A > ALT_D).
    [변경5] PART G를 '모르겠다 예측' 대신 '테스트셋 예측결과 저장'으로 재설계
      (미지의 그룹이 없으므로).
    PART D~F(트리모델 8종 + 소프트보팅 튜닝/비교 구조)는 v7과 동일 로직을 그대로 재사용.

v9 변경 사항 (v8 실측 결과 반영 — class_weight를 쓰지 않는 쪽이 더 나은 모델이 있었음)
    [수정7] RF/ET: class_weight를 고정하지 않고 그리드서치 옵션(None vs 'balanced_subsample')
      으로 전환 — v8에서 RF/ET 둘 다 balanced_tuned가 baseline보다 나빴는데(이번 세그먼트는
      최소클래스가 18%대라 불균형이 심하지 않아 balanced가 항상 유리하지 않음), 그리드가
      직접 유불리를 판단하게 함.
    [수정8] XGBoost: class_weight 네이티브 옵션이 없어 sample_weight 적용/미적용 그리드서치를
      각각 따로 돌린 뒀 test macro F1이 더 나은 쪽을 채택하는 방식으로 동일한 효과를 냄.
    [수정9] CatBoost: auto_class_weights도 고정하지 않고 그리드서치 옵션(None vs 'Balanced')으로 전환.
    [수정10] LightGBM: gap이 가장 컸던(0.2685) 모델이라 정규화를 강화 — min_child_samples
      상한을 200까지 확장, num_leaves 상한은 63->31로 축소. class_weight도 그리드서치 옵션화.
    [수정11] Voting 앙상블: 예전엔 4개 멤버 모두 무조건 balanced_tuned를 썼는데, 멤버별로
      baseline/balanced_tuned 중 실제 test macro F1이 더 높은 쪽을 자동 선택하도록 변경.

v10 변경 사항 (v9 실측 결과 반영 — 상위 후보 간 점수차가 노이즈인지 확인 필요)
    [수정12] PART E-2 신설: test macro F1 상위 4개(모델,상태) 조합에 대해 전체 데이터로
      5-fold 층화 교차검증(cross_val_score)을 추가 실행 — 단일 20% 홀드아웃에서의 순위가
      실제로 안정적인지, 우연인지 평균±표준편차로 확인. Voting은 clone()이 안 되는 커스텀
      클래스라 별도의 sklearn 호환 SoftVotingEnsembleCV로 매 폴드 재학습하도록 처리.
    [수정13] Voting을 단순평균에서 멤버별 test F1 비례 가중평균으로 변경(비교용으로 단순평균
      버전도 같이 출력해서 실제로 가중평균이 나은지 확인 가능).
    [수정14] PART B에 결제_이진 임계값(USD15) 민감도 체크 함수 추가 — ALT_C(업셀후보)가
      계속 가장 약한 클래스로 나오는 것과 관련해, 임계값이 애매한 지점일 가능성을 참고용으로
      진단(세그먼트 정의 자체를 바꾸는 함수는 아님).
    ※ GridSearchCV의 cv=3은 그대로 유지 — 이건 하이퍼파라미터 선택에만 관여하고 baseline/
      Voting에는 애초에 적용되지 않아 이번 문제(상위 후보 순위 신뢰도)와 무관하기 때문.

※ 기존 '이탈방어' 방향 버전은 v7 파일에 그대로 남아있으므로, 필요시 두 방향을
  나란히 비교하며 최종 방향을 확정할 수 있습니다.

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

df = pd.read_csv('ott_clean_filtered.csv', encoding='cp949')

# ── A-1. 의미적 모순 응답 제거 ──────────────────────────────────────────
# 가구원수=1명(본인 혼자) & 자녀동거여부=예(자녀와 동거) → 논리적으로 양립 불가능.
n_before = len(df)
contradiction_mask = (df['가구원수'] == '1명') & (df['자녀동거여부'] == '예')
n_contradiction = contradiction_mask.sum()
df = df[~contradiction_mask].reset_index(drop=True)
print(f'[데이터 정제] 모순 응답(가구원수=1명 & 자녀동거여부=예) {n_contradiction}건 '
      f'({n_contradiction/n_before*100:.2f}%) 제거 → {n_before} -> {len(df)}')

# ── A-2. 결측치 처리 ─────────────────────────────────────────────────────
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

# ── A-3. [변경2] '모르겠다' 분리 없음 — 전체를 그대로 분석대상으로 사용 ──
df_clean = df.reset_index(drop=True)
print(f'전체 분석대상: {len(df_clean)}명 (모르겠다 분리 없음 — 결제금액/이용시간은 전원 실측값 보유)')

# ══════════════════════════════════════════════════════════════════════════
# PART B. [변경1] 가치/참여도 세그멘테이션 — 결제금액 x 이용시간 (2x2 완전요인설계)
# ══════════════════════════════════════════════════════════════════════════

# 결제금액 이진화: USD 15 이상(고결제) vs 미만(저결제)
PAY_HIGH_CATS = ['USD 15-19', 'USD 20-29', 'USD 30이상']
df_clean['결제_이진'] = df_clean['OTT월지불금액_USD구간'].apply(lambda x: 1 if x in PAY_HIGH_CATS else 0)

# 이용시간 이진화: 2시간 이상(고이용) vs 미만(저이용)
TIME_HIGH_CATS = ['2시간~3시간 미만', '3시간~4시간 미만', '4시간~5시간 미만', '5시간~6시간', '6시간 이상']
df_clean['이용시간_이진'] = df_clean['하루평균이용시간(주중)'].apply(lambda x: 1 if x in TIME_HIGH_CATS else 0)

SEG_ALT_LABELS = {
    (1, 1): ('ALT_A', '파워유저(고결제-고이용)'),
    (1, 0): ('ALT_B', '가격민감/이탈위험(고결제-저이용)'),
    (0, 1): ('ALT_C', '업셀후보(저결제-고이용)'),
    (0, 0): ('ALT_D', '저관여(저결제-저이용)'),
}
df_clean['Segment'] = df_clean.apply(
    lambda r: SEG_ALT_LABELS[(r['결제_이진'], r['이용시간_이진'])][0], axis=1)
SEGMENT_LABELS = {c: label for c, label in SEG_ALT_LABELS.values()}

print('\n=== [Segment] 결제금액 x 이용시간 — 2x2 매트릭스 분포 ===')
for code, (c, label) in SEG_ALT_LABELS.items():
    pct = (df_clean['Segment'] == c).mean() * 100
    print(f'  {c} ({label}): {pct:.1f}%')


def sensitivity_check_payment_threshold(alt_high_cats):
    """결제_이진 임계값을 바꾸면 '고결제' 비중이 얼마나 달라지는지 확인하는 민감도 체크.
    실제로 세그먼트 정의를 바꾸는 함수가 아니라 참고용 진단 함수(ALT_C 업셀후보가 계속
    가장 약한 클래스로 나오는 것과 관련 — 임계값이 ALT_A/ALT_C를 가르기 애매한 지점일
    가능성을 확인하기 위함)."""
    alt_high = df_clean['OTT월지불금액_USD구간'].isin(alt_high_cats)
    print(f"[민감도체크] 결제_이진 임계값={alt_high_cats} 적용 시 고결제 비중: "
          f"{alt_high.mean()*100:.1f}% (현재 기준 USD15+: {(df_clean['결제_이진']==1).mean()*100:.1f}%)")


sensitivity_check_payment_threshold(['USD 10-14', 'USD 15-19', 'USD 20-29', 'USD 30이상'])  # USD10 이상 기준
sensitivity_check_payment_threshold(['USD 20-29', 'USD 30이상'])  # USD20 이상 기준

# ══════════════════════════════════════════════════════════════════════════
# PART C. 독립변수(X) 구성 — 라벨 생성에 쓴 결제금액/이용시간(주중)만 배제
#   [변경3] 3대행동 변수(신규OTT등장시행동/해지경험유무/OTT개수에대한생각)는 이번 타겟과
#   무관하므로 그대로 피처로 사용 가능 — v7보다 피처가 더 풍부해짐.
# ══════════════════════════════════════════════════════════════════════════

SOURCE_COLS_TO_EXCLUDE = ['OTT월지불금액_USD구간', '하루평균이용시간(주중)']

ORDINAL_MAPS = {
    '연령': ['15-19', '20-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54'],
    '가구원수': ['1명', '2명', '3명', '4명', '5명 이상'],
    '가구월평균소득_USD구간': ['USD 3,000미만', 'USD 3,000-4,999', 'USD 5,000-7,999',
                        'USD 8,000-11,999', 'USD 12,000-19,999', 'USD 20,000이상'],
    'OTT이용빈도': ['그외', '주1-2일', '주3-4일', '주5-6일', '매일'],
    '하루평균이용시간(주말)': ['30분 미만', '30분~1시간 미만', '1시간~2시간', '2시간~3시간 미만',
                        '3시간~4시간 미만', '4시간~5시간 미만', '5시간~6시간', '6시간 이상'],
    'OTT개수에대한생각': ['매우적다', '적다', '적당하다', '많다', '매우많다'],
}
NOMINAL_COLS_FULL = ['국가명', '성별', '직업', '자녀동거여부', '이용장소(주중)', '이용장소(주말)',
                     '주이용기기(OTT한정)', '동반시청', '신규OTT등장시행동', '해지경험유무']

ORDINAL_COLS = [c for c in ORDINAL_MAPS if c not in SOURCE_COLS_TO_EXCLUDE]
NOMINAL_COLS = [c for c in NOMINAL_COLS_FULL if c not in SOURCE_COLS_TO_EXCLUDE]
FEATURE_COLS = ORDINAL_COLS + NOMINAL_COLS

print(f'\n[분류분석] 독립변수 {len(FEATURE_COLS)}개 (순서형 {len(ORDINAL_COLS)} + 명목형 {len(NOMINAL_COLS)})')
print('  순서형:', ORDINAL_COLS)
print('  명목형:', NOMINAL_COLS)

feature_raw = df_clean[FEATURE_COLS].copy()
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

X = feature_encoded.reset_index(drop=True)
seg_code_to_int = {c: i for i, c in enumerate(sorted(df_clean['Segment'].unique()))}
int_to_seg_code = {i: c for c, i in seg_code_to_int.items()}
y = df_clean['Segment'].map(seg_code_to_int).reset_index(drop=True)

print('\n[분류분석] 최종 feature 개수 (순서형+원-핫):', len(feature_cols_final))
print('학습 데이터 shape:', X.shape)
print('세그먼트 코드 매핑:', {i: f'{c}({SEGMENT_LABELS[c]})' for c, i in seg_code_to_int.items()})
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
# 가치/참여도 목적 가중치 (세그먼트별 "액션 우선순위" 기준)
#   ALT_B 가격민감/이탈위험(0.35, 고결제인데 저이용 — 가치 인식 저하로 해지 위험 최고)
#   > ALT_C 업셀후보(0.30, 저결제인데 고이용 — 상위요금제 전환 여력 큼)
#   > ALT_A 파워유저(0.20, 이미 최적 상태 — 만족도 유지가 주 목적)
#   > ALT_D 저관여(0.15, 결제/이용 둘 다 낮음 — 우선순위 최하)
# ※ '이탈방어' 목적이던 v7의 BUSINESS_WEIGHTS(SEG2_*)와는 다른 타겟이므로 전면 재정의함.
#   실제 비즈니스 우선순위(성장 vs 방어 vs 수익화)에 따라 숫자는 조정 가능.
# ══════════════════════════════════════════════════════════════════════════
BUSINESS_WEIGHTS = {'ALT_B': 0.35, 'ALT_C': 0.30, 'ALT_A': 0.20, 'ALT_D': 0.15}
_biz_weight_vec = [BUSINESS_WEIGHTS[int_to_seg_code[i]] for i in label_order]


def business_weighted_f1(y_true, y_pred):
    """세그먼트별 F1에 비즈니스 가중치를 곱해 합산 (macro F1처럼 클래스 동일가중이 아니라
    '가치/참여도 액션 우선순위'에 더 중요한 세그먼트에 더 큰 가중치를 준 버전)."""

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
             'min_samples_leaf': [1, 5, 10, 20, 50], 'max_features': ['sqrt', 'log2'],
             'class_weight': [None, 'balanced_subsample']}  # [v9] 불균형처리 여부 자체를 그리드서치 대상으로
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42),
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
             'min_samples_leaf': [1, 5, 10, 20, 50], 'max_features': ['sqrt', 'log2'],
             'class_weight': [None, 'balanced_subsample']}  # [v9] 불균형처리 여부 자체를 그리드서치 대상으로
grid_et = GridSearchCV(ExtraTreesClassifier(random_state=42),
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

# [v9] XGBoost는 RF/ET처럼 class_weight를 파라미터 그리드에 넣을 수 없음(그런 네이티브 옵션이
# 없음 — sample_weight를 fit()에 직접 넘겨야 함). 그래서 "불균형처리 적용 그리드서치"와
# "미적용 그리드서치"를 각각 따로 돌려서 test macro F1이 더 나은 쪽을 채택하는 방식으로
# 사실상 동일한 효과(불균형처리 여부를 탐색 대상에 포함)를 낸다.
grid_xgb_weighted = GridSearchCV(
    xgb.XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=1,
                       subsample=0.85, colsample_bytree=0.85, reg_lambda=5),
    xgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_xgb_weighted.fit(train_x, train_y, sample_weight=sw_train)
m_weighted = evaluate('XGBoost_weighted', grid_xgb_weighted.best_estimator_)

grid_xgb_plain = GridSearchCV(
    xgb.XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=1,
                       subsample=0.85, colsample_bytree=0.85, reg_lambda=5),
    xgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_xgb_plain.fit(train_x, train_y)
m_plain = evaluate('XGBoost_plain', grid_xgb_plain.best_estimator_)

if m_weighted['f1_test'] >= m_plain['f1_test']:
    grid_xgb, m2 = grid_xgb_weighted, m_weighted
    print(f"[XGBoost-불균형처리+튜닝] sample_weight 적용 버전 채택 "
          f"(적용 test F1 {m_weighted['f1_test']:.4f} >= 미적용 {m_plain['f1_test']:.4f})")
else:
    grid_xgb, m2 = grid_xgb_plain, m_plain
    print(f"[XGBoost-불균형처리+튜닝] sample_weight 미적용 버전 채택 "
          f"(미적용 test F1 {m_plain['f1_test']:.4f} > 적용 {m_weighted['f1_test']:.4f})")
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

# [v9] 정규화 강화: gap이 제일 컸던(0.2685) 모델이라 min_child_samples 상한을 200까지 올리고
# num_leaves 상한도 63->31로 낮춰서 더 강한 규제 조합도 탐색 대상에 포함. class_weight도
# 고정하지 않고 그리드서치 옵션으로 전환(RF/ET와 동일한 이유 — 지금 클래스 불균형이 심하지
# 않아 balanced가 항상 유리하다는 보장이 없음).
lgb_params = {'n_estimators': [200, 300], 'num_leaves': [15, 31],
              'min_child_samples': [50, 100, 150, 200], 'class_weight': [None, 'balanced']}
grid_lgb = GridSearchCV(
    lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=1, learning_rate=0.05),
    lgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_lgb.fit(train_x, train_y)  # class_weight를 그리드서치가 직접 선택(None vs 'balanced')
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
# [v9] auto_class_weights도 고정하지 않고 그리드서치 옵션으로 전환
cat_params = {'iterations': [200, 300], 'depth': [4, 6, 8], 'learning_rate': [0.05, 0.1],
              'auto_class_weights': [None, 'Balanced']}
grid_cat = GridSearchCV(
    CatBoostClassifier(random_state=42, verbose=0, thread_count=1, l2_leaf_reg=5),
    cat_params, cv=3, scoring='f1_macro', n_jobs=-1)
grid_cat.fit(train_x, train_y)  # auto_class_weights를 그리드서치가 직접 선택(None vs 'Balanced')
m2 = evaluate('CatBoost_balanced_tuned', grid_cat.best_estimator_)
print(f"[CatBoost-불균형처리+튜닝] best params: {grid_cat.best_params_}")
print(f"[CatBoost-불균형처리+튜닝] train F1: {m2['f1_train']:.4f} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")

results['CatBoost'] = {'baseline': (cat_base, m), 'balanced_tuned': (grid_cat.best_estimator_, m2)}

# ── D-9. Soft Voting 앙상블 ────────────────────────────────────────────
# 각 모델이 잘 맞히는 세그먼트가 서로 다르다는 점에 착안 — 이미 학습된 모델들의
# predict_proba를 평균내는 경량 소프트보팅. sklearn VotingClassifier와 달리 개별 모델을
# 재학습하지 않고 그대로 재사용하므로 추가 학습비용이 거의 없다.
# [v9 변경] 예전엔 무조건 balanced_tuned를 썼는데, RF/ET/XGBoost/CatBoost는 balanced_tuned가
# baseline보다 오히려 나빴던 사례가 있었음 — 그래서 각 멤버 모델마다 baseline과
# balanced_tuned 중 test macro F1이 더 높은 쪽을 자동으로 골라서 앙상블을 구성한다.
print('\n' + '=' * 70 + '\n[Voting Ensemble]\n' + '=' * 70)

VOTING_MEMBERS = ['RF', 'LightGBM', 'XGBoost', 'CatBoost']


def pick_best_state(name):
    states = results[name]
    if states['baseline'][1]['f1_test'] >= states['balanced_tuned'][1]['f1_test']:
        return 'baseline'
    return 'balanced_tuned'


voting_member_states = {name: pick_best_state(name) for name in VOTING_MEMBERS}
for name, state in voting_member_states.items():
    print(f"[Voting] {name}: '{state}' 상태 채택 (test F1 {results[name][state][1]['f1_test']:.4f})")


class SoftVotingEnsemble:
    """이미 학습된 모델들의 predict_proba를 평균내는 소프트보팅 래퍼.
    [v10] weights를 주면 단순평균이 아니라 가중평균(성능 좋은 멤버 목소리를 더 반영)."""

    def __init__(self, fitted_models, names, weights=None):
        self.fitted_models = fitted_models
        self.names = names
        self.weights = weights  # None이면 단순평균(균등가중)과 동일

    def predict_proba(self, X):
        probas = [m.predict_proba(X) for m in self.fitted_models]
        return np.average(probas, axis=0, weights=self.weights)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# [v10] 각 멤버의 test macro F1에 비례하는 가중치 계산 (성능 좋은 모델 목소리를 더 반영)
member_f1s = {name: results[name][voting_member_states[name]][1]['f1_test'] for name in VOTING_MEMBERS}
_total_f1 = sum(member_f1s.values())
member_weights = {name: f1 / _total_f1 for name, f1 in member_f1s.items()}
print('[Voting] 멤버별 가중치(test F1 비례):', {k: round(v, 4) for k, v in member_weights.items()})

voting_members_models = [results[name][voting_member_states[name]][0] for name in VOTING_MEMBERS]
voting_weight_vec = [member_weights[name] for name in VOTING_MEMBERS]
voting_clf = SoftVotingEnsemble(voting_members_models, VOTING_MEMBERS, weights=voting_weight_vec)

m_vote = evaluate('Voting_ensemble', voting_clf)
print(f"[Voting-가중소프트보팅] test F1: {m_vote['f1_test']:.4f} / gap: {m_vote['gap']:.4f} "
      f"/ biz F1: {m_vote['biz_f1_test']:.4f}")

# [v10] 비교용: 단순평균(균등가중) 버전도 같이 찍어서 가중평균이 실제로 더 나은지 확인
voting_clf_equal = SoftVotingEnsemble(voting_members_models, VOTING_MEMBERS, weights=None)
m_vote_equal = evaluate('Voting_equal_weight', voting_clf_equal)
print(f"[Voting-단순평균(비교용)] test F1: {m_vote_equal['f1_test']:.4f} / gap: {m_vote_equal['gap']:.4f} "
      f"/ biz F1: {m_vote_equal['biz_f1_test']:.4f}")
if m_vote['f1_test'] < m_vote_equal['f1_test']:
    print("  → 이번 데이터에서는 단순평균이 가중평균보다 나았습니다. 필요시 voting_clf를 "
          "voting_clf_equal로 교체하세요.")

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

# ══════════════════════════════════════════════════════════════════════════
# PART E-2. [v10] 상위 후보 cross_val_score(cv=5) 검증 — 단일 test split 우연 여부 확인
#   GridSearchCV의 cv는 하이퍼파라미터 선택에만 쓰이고, 지금까지 비교해온 test F1은
#   고정된 20% 홀드아웃 하나에 대한 점수다. 상위 후보들의 점수 차이(0.01~0.02 수준)가
#   진짜 모델 우위인지 이 특정 split의 우연인지 확인하기 위해, 전체 데이터(X, y)에 대해
#   별도로 5-fold 층화 교차검증을 돌려 평균±표준편차로 비교한다.
# ══════════════════════════════════════════════════════════════════════════
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.base import BaseEstimator, ClassifierMixin, clone

print('\n' + '=' * 70 + '\n[PART E-2] 상위 후보 cross_val_score(cv=5) 검증\n' + '=' * 70)


class SoftVotingEnsembleCV(BaseEstimator, ClassifierMixin):
    """SoftVotingEnsemble의 sklearn 호환 버전 — cross_val_score/clone이 쓸 수 있도록
    fit()에서 매 폴드마다 멤버 모델들을 새로 학습한다(기존 SoftVotingEnsemble은 이미
    학습된 모델을 재사용하는 경량판이라 재학습이 필요한 교차검증에는 못 씀)."""

    def __init__(self, estimators=None, names=None, weights=None):
        self.estimators = estimators
        self.names = names
        self.weights = weights

    def fit(self, X, y):
        self.fitted_ = [clone(est).fit(X, y) for est in self.estimators]
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        probas = [m.predict_proba(X) for m in self.fitted_]
        return np.average(probas, axis=0, weights=self.weights)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# summary_df에서 test macro F1 상위 4개 (모델,상태) 조합을 자동으로 선정
top_candidates = summary_df.sort_values('test_macro_f1', ascending=False).head(4)
print('검증 대상(test macro F1 상위 4개):')
print(top_candidates[['test_macro_f1']].round(4))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}
for (name, state) in top_candidates.index:
    if name == 'Voting':
        # Voting은 clone()이 안 되는 커스텀 클래스라 전용 CV 래퍼로 매 폴드 재학습
        estimator = SoftVotingEnsembleCV(
            estimators=[clone(results[m][voting_member_states[m]][0]) for m in VOTING_MEMBERS],
            names=VOTING_MEMBERS, weights=voting_weight_vec)
    else:
        estimator = results[name][state][0]  # sklearn/xgboost/lightgbm/catboost 모델은 clone 가능
    try:
        scores = cross_val_score(estimator, X, y, cv=skf, scoring='f1_macro', n_jobs=-1)
        cv_results[f'{name}({state})'] = scores
        print(f"{name}({state}): {scores.mean():.4f} ± {scores.std():.4f}  [폴드별: {np.round(scores, 4)}]")
    except Exception as e:
        print(f"{name}({state}): cross_val_score 실패 — {e}")

if cv_results:
    cv_summary = pd.DataFrame({k: pd.Series(v) for k, v in cv_results.items()})
    print('\n[교차검증 요약 — 평균 ± 표준편차]')
    print(cv_summary.agg(['mean', 'std']).T.sort_values('mean', ascending=False).round(4))
    print('\n※ 평균이 가장 높으면서 표준편차도 작은 모델이 "이 특정 split에서 운이 좋았던 게 아니라 '
          '실제로 안정적으로 좋은" 모델입니다. 단일 test F1 순위와 이 순위가 다르면 후자를 더 신뢰하세요.')

# [데이터 정제] 모순 응답(가구원수=1명 & 자녀동거여부=예) 116건 (0.69%) 제거 → 16743 -> 16627
# 전체 분석대상: 16627명 (모르겠다 분리 없음 — 결제금액/이용시간은 전원 실측값 보유)

# === [Segment] 결제금액 x 이용시간 — 2x2 매트릭스 분포 ===
#   ALT_A (파워유저(고결제-고이용)): 40.6%
#   ALT_B (가격민감/이탈위험(고결제-저이용)): 18.1%
#   ALT_C (업셀후보(저결제-고이용)): 22.4%
#   ALT_D (저관여(저결제-저이용)): 18.9%
# [민감도체크] 결제_이진 임계값=['USD 10-14', 'USD 15-19', 'USD 20-29', 'USD 30이상'] 적용 시 고결제 비중: 69.2% (현재 기준 USD15+: 58.6%)
# [민감도체크] 결제_이진 임계값=['USD 20-29', 'USD 30이상'] 적용 시 고결제 비중: 43.0% (현재 기준 USD15+: 58.6%)

# [분류분석] 독립변수 16개 (순서형 6 + 명목형 10)
#   순서형: ['연령', '가구원수', '가구월평균소득_USD구간', 'OTT이용빈도', '하루평균이용시간(주말)', 'OTT개수에대한생각']
#   명목형: ['국가명', '성별', '직업', '자녀동거여부', '이용장소(주중)', '이용장소(주말)', '주이용기기(OTT한정)', '동반시청', '신규OTT등장시행동', '해지경험유무']

# [분류분석] 최종 feature 개수 (순서형+원-핫): 60
# 학습 데이터 shape: (16627, 60)
# 세그먼트 코드 매핑: {0: 'ALT_A(파워유저(고결제-고이용))', 1: 'ALT_B(가격민감/이탈위험(고결제-저이용))', 2: 'ALT_C(업셀후보(저결제-고이용))', 3: 'ALT_D(저관여(저결제-저이용))'}

# ======================================================================
# [DT]
# ======================================================================
# [DT-기본상태] train F1: 0.9979 / test F1: 0.5125 / gap: 0.4854
# [DT-불균형처리+튜닝] best params: {'max_depth': 10, 'min_samples_leaf': 20, 'min_samples_split': 100}
# [DT-불균형처리+튜닝] train F1: 0.5569 / test F1: 0.5183 / gap: 0.0386

# ======================================================================
# [RF]
# ======================================================================
# [RF-기본상태] train F1: 0.9979 / test F1: 0.5862 / gap: 0.4117
# [RF-불균형처리+튜닝] best params: {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 400}
# [RF-불균형처리+튜닝] train F1: 0.7410 / test F1: 0.5697 / gap: 0.1713

# ======================================================================
# [ET]
# ======================================================================
# [ET-기본상태] train F1: 0.9979 / test F1: 0.5773 / gap: 0.4206
# [ET-불균형처리+튜닝] best params: {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 400}
# [ET-불균형처리+튜닝] train F1: 0.7804 / test F1: 0.5655 / gap: 0.2149

# ======================================================================
# [AdaBoost]
# ======================================================================
# [AdaBoost-기본상태] train F1: 0.4688 / test F1: 0.4770 / gap: -0.0082
# [AdaBoost-불균형처리+튜닝] best params: {'estimator__max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 200}
# [AdaBoost-불균형처리+튜닝] train F1: 0.5466 / test F1: 0.5205 / gap: 0.0261
# [AdaBoost-불균형처리+튜닝] 실제 사용된 약한학습기 수: 85 / 요청한 200
#   → 요청한 200개 중 85개까지만 학습되고 조기종료됐습니다(1개보단 낫지만 여전히 조기종료가 발생함).

# ======================================================================
# [XGBoost]
# ======================================================================
# [XGBoost-기본상태] train F1: 0.7918 / test F1: 0.5597 / gap: 0.2321
# [XGBoost-불균형처리+튜닝] sample_weight 미적용 버전 채택 (미적용 test F1 0.5580 > 적용 0.5553)
# [XGBoost-불균형처리+튜닝] best params: {'learning_rate': 0.1, 'max_depth': 6, 'min_child_weight': 5, 'n_estimators': 250}
# [XGBoost-불균형처리+튜닝] train F1: 0.7250 / test F1: 0.5580 / gap: 0.1670

# ======================================================================
# [LightGBM]
# ======================================================================
# [LightGBM-기본상태] train F1: 0.6925 / test F1: 0.5661 / gap: 0.1264
# [LightGBM-불균형처리+튜닝] best params: {'class_weight': 'balanced', 'min_child_samples': 50, 'n_estimators': 300, 'num_leaves': 15}
# [LightGBM-불균형처리+튜닝] train F1: 0.6484 / test F1: 0.5596 / gap: 0.0888

# ======================================================================
# [CatBoost]
# ======================================================================
# [CatBoost-기본상태] train F1: 0.8090 / test F1: 0.5634 / gap: 0.2455
# D:\anaconda3\Lib\site-packages\sklearn\model_selection\_validation.py:516: FitFailedWarning: 
# 36 fits failed out of a total of 72.
# The score on these train-test partitions for these parameters will be set to nan.
# If these failures are not expected, you can try to debug them by setting error_score='raise'.

# Below are more details about the failures:
# --------------------------------------------------------------------------------
# 36 fits failed with the following error:
# Traceback (most recent call last):
#   File "D:\anaconda3\Lib\site-packages\sklearn\model_selection\_validation.py", line 859, in _fit_and_score
#     estimator.fit(X_train, y_train, **fit_params)
#     ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#   File "D:\anaconda3\Lib\site-packages\catboost\core.py", line 5547, in fit
#     self._fit(X, y, cat_features, text_features, embedding_features, None, graph, sample_weight, None, None, None, None, baseline, use_best_model,
#     ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#               eval_set, verbose, logging_level, plot, plot_file, column_description, verbose_eval, metric_period,
#               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#               silent, early_stopping_rounds, save_snapshot, snapshot_file, snapshot_interval, init_model, callbacks, log_cout, log_cerr)
#               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#   File "D:\anaconda3\Lib\site-packages\catboost\core.py", line 2701, in _fit
#     train_params = self._prepare_train_params(
#         X=X, y=y, cat_features=cat_features, text_features=text_features, embedding_features=embedding_features,
#     ...<6 lines>...
#         callbacks=callbacks
#     )
#   File "D:\anaconda3\Lib\site-packages\catboost\core.py", line 2627, in _prepare_train_params
#     _check_train_params(params)
#     ~~~~~~~~~~~~~~~~~~~^^^^^^^^
#   File "_catboost.pyx", line 7029, in _catboost._check_train_params
#   File "_catboost.pyx", line 7051, in _catboost._check_train_params
# _catboost.CatBoostError: catboost/private/libs/options/json_helper.h:41: Can't parse parameter "auto_class_weights" with value: null

#   warnings.warn(some_fits_failed_message, FitFailedWarning)
# D:\anaconda3\Lib\site-packages\sklearn\model_selection\_search.py:1135: UserWarning: One or more of the test scores are non-finite: [       nan        nan        nan        nan        nan        nan
#         nan        nan        nan        nan        nan        nan
#  0.54348417 0.55300293 0.55060527 0.55594118 0.55549831 0.55958542
#  0.56122197 0.55890172 0.56313622 0.56588597 0.56594014 0.56532287]
#   warnings.warn(
# [CatBoost-불균형처리+튜닝] best params: {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.05}
# [CatBoost-불균형처리+튜닝] train F1: 0.6771 / test F1: 0.5651 / gap: 0.1121

# ======================================================================
# [Voting Ensemble]
# ======================================================================
# [Voting] RF: 'baseline' 상태 채택 (test F1 0.5862)
# [Voting] LightGBM: 'baseline' 상태 채택 (test F1 0.5661)
# [Voting] XGBoost: 'baseline' 상태 채택 (test F1 0.5597)
# [Voting] CatBoost: 'balanced_tuned' 상태 채택 (test F1 0.5651)
# [Voting] 멤버별 가중치(test F1 비례): {'RF': 0.2574, 'LightGBM': 0.2486, 'XGBoost': 0.2458, 'CatBoost': 0.2482}
# [Voting-가중소프트보팅] test F1: 0.5834 / gap: 0.2981 / biz F1: 0.5573
# [Voting-단순평균(비교용)] test F1: 0.5842 / gap: 0.2931 / biz F1: 0.5581
#   → 이번 데이터에서는 단순평균이 가중평균보다 나았습니다. 필요시 voting_clf를 voting_clf_equal로 교체하세요.

# ======================================================================
# [PART E] 기본상태 vs 불균형처리+튜닝 — 종합 비교
# ======================================================================
#                          train_macro_f1  ...  biz_weighted_f1
# model    상태                              ...                 
# DT       baseline                0.9979  ...           0.4865
#          balanced_tuned          0.5569  ...           0.5015
# RF       baseline                0.9979  ...           0.5585
#          balanced_tuned          0.7410  ...           0.5483
# ET       baseline                0.9979  ...           0.5509
#          balanced_tuned          0.7804  ...           0.5450
# AdaBoost baseline                0.4688  ...           0.4444
#          balanced_tuned          0.5466  ...           0.4975
# XGBoost  baseline                0.7918  ...           0.5325
#          balanced_tuned          0.7250  ...           0.5287
# LightGBM baseline                0.6925  ...           0.5386
#          balanced_tuned          0.6484  ...           0.5393
# CatBoost baseline                0.8090  ...           0.5358
#          balanced_tuned          0.6771  ...           0.5455
# Voting   baseline                0.8815  ...           0.5573
#          balanced_tuned          0.8815  ...           0.5573

# [16 rows x 8 columns]

# [모델별 개선폭 (불균형처리+튜닝 - 기본상태) — macro F1 vs 이탈방어 가중 F1]
#           baseline_macro_f1  ...  biz_f1_개선폭
# model                        ...            
# AdaBoost             0.4770  ...      0.0531
# DT                   0.5125  ...      0.0150
# CatBoost             0.5634  ...      0.0096
# Voting               0.5834  ...      0.0000
# XGBoost              0.5597  ...     -0.0038
# LightGBM             0.5661  ...      0.0007
# ET                   0.5773  ...     -0.0059
# RF                   0.5862  ...     -0.0103

# [8 rows x 6 columns]

# [참고] macro F1 1위 모델과 biz_weighted_f1 1위 모델이 다를 수 있습니다.
#   macro_f1 1위: Voting
#   biz_weighted_f1 1위: Voting

# --- DT (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.70      0.52      0.60      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.44      0.51      0.47       601
#      ALT_C(업셀후보(저결제-고이용))       0.40      0.51      0.45       746
#       ALT_D(저관여(저결제-저이용))       0.55      0.57      0.56       630

#                  accuracy                           0.53      3326
#                 macro avg       0.52      0.53      0.52      3326
#              weighted avg       0.55      0.53      0.53      3326

# Confusion Matrix:
#  [[703 182 411  53]
#  [ 82 305  76 138]
#  [193  67 380 106]
#  [ 30 144  94 362]]

# --- RF (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.72      0.64      0.68      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.44      0.58      0.50       601
#      ALT_C(업셀후보(저결제-고이용))       0.50      0.46      0.48       746
#       ALT_D(저관여(저결제-저이용))       0.60      0.64      0.62       630

#                  accuracy                           0.59      3326
#                 macro avg       0.57      0.58      0.57      3326
#              weighted avg       0.60      0.59      0.59      3326

# Confusion Matrix:
#  [[857 226 234  32]
#  [ 90 349  39 123]
#  [210  80 343 113]
#  [ 29 132  66 403]]

# --- ET (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.72      0.62      0.67      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.45      0.59      0.51       601
#      ALT_C(업셀후보(저결제-고이용))       0.49      0.45      0.47       746
#       ALT_D(저관여(저결제-저이용))       0.59      0.65      0.62       630

#                  accuracy                           0.58      3326
#                 macro avg       0.56      0.58      0.57      3326
#              weighted avg       0.60      0.58      0.58      3326

# Confusion Matrix:
#  [[832 234 248  35]
#  [ 90 354  47 110]
#  [190  74 338 144]
#  [ 37 132  52 409]]

# --- AdaBoost (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.67      0.58      0.62      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.39      0.63      0.48       601
#      ALT_C(업셀후보(저결제-고이용))       0.43      0.36      0.39       746
#       ALT_D(저관여(저결제-저이용))       0.63      0.56      0.59       630

#                  accuracy                           0.53      3326
#                 macro avg       0.53      0.53      0.52      3326
#              weighted avg       0.56      0.53      0.54      3326

# Confusion Matrix:
#  [[785 288 258  18]
#  [ 92 376  35  98]
#  [262 128 267  89]
#  [ 36 184  59 351]]

# --- XGBoost (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.64      0.81      0.72      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.51      0.42      0.46       601
#      ALT_C(업셀후보(저결제-고이용))       0.54      0.37      0.44       746
#       ALT_D(저관여(저결제-저이용))       0.62      0.61      0.62       630

#                  accuracy                           0.60      3326
#                 macro avg       0.58      0.55      0.56      3326
#              weighted avg       0.59      0.60      0.59      3326

# Confusion Matrix:
#  [[1087  105  132   25]
#  [ 184  253   40  124]
#  [ 334   44  278   90]
#  [  82   98   64  386]]

# --- LightGBM (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.72      0.57      0.64      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.45      0.57      0.50       601
#      ALT_C(업셀후보(저결제-고이용))       0.45      0.49      0.47       746
#       ALT_D(저관여(저결제-저이용))       0.61      0.64      0.62       630

#                  accuracy                           0.57      3326
#                 macro avg       0.56      0.57      0.56      3326
#              weighted avg       0.59      0.57      0.57      3326

# Confusion Matrix:
#  [[775 220 322  32]
#  [ 82 345  50 124]
#  [199  75 369 103]
#  [ 26 131  70 403]]

# --- CatBoost (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.72      0.59      0.64      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.45      0.59      0.51       601
#      ALT_C(업셀후보(저결제-고이용))       0.46      0.50      0.48       746
#       ALT_D(저관여(저결제-저이용))       0.63      0.62      0.62       630

#                  accuracy                           0.57      3326
#                 macro avg       0.56      0.58      0.57      3326
#              weighted avg       0.59      0.57      0.58      3326

# Confusion Matrix:
#  [[791 226 303  29]
#  [ 77 357  55 112]
#  [205  77 370  94]
#  [ 32 134  71 393]]

# --- Voting (불균형처리+튜닝) ---
#                            precision    recall  f1-score   support

#      ALT_A(파워유저(고결제-고이용))       0.68      0.79      0.73      1349
# ALT_B(가격민감/이탈위험(고결제-저이용))       0.50      0.48      0.49       601
#      ALT_C(업셀후보(저결제-고이용))       0.58      0.42      0.49       746
#       ALT_D(저관여(저결제-저이용))       0.62      0.64      0.63       630

#                  accuracy                           0.62      3326
#                 macro avg       0.60      0.58      0.58      3326
#              weighted avg       0.61      0.62      0.61      3326

# Confusion Matrix:
#  [[1068  129  128   24]
#  [ 152  287   32  130]
#  [ 295   46  311   94]
#  [  55  113   61  401]]

# [PART E] 위 비교표를 보고 아래 PART F에서 BEST_MODEL_NAME / BEST_STATE를 직접 지정하세요.
#   선택 가능한 모델명: ['DT', 'RF', 'ET', 'AdaBoost', 'XGBoost', 'LightGBM', 'CatBoost', 'Voting']

# ======================================================================
# [PART E-2] 상위 후보 cross_val_score(cv=5) 검증
# ======================================================================
# 검증 대상(test macro F1 상위 4개):
#                        test_macro_f1
# model  상태                           
# RF     baseline               0.5862
# Voting baseline               0.5834
#        balanced_tuned         0.5834
# ET     baseline               0.5773
# RF(baseline): 0.5845 ± 0.0113  [폴드별: [0.5887 0.5831 0.5838 0.5659 0.6008]]
# Voting(baseline): 0.5915 ± 0.0119  [폴드별: [0.6019 0.5788 0.5936 0.577  0.6064]]
# Voting(balanced_tuned): 0.5915 ± 0.0119  [폴드별: [0.6019 0.5788 0.5936 0.577  0.6064]]
# ET(baseline): 0.5674 ± 0.0100  [폴드별: [0.572  0.5658 0.5685 0.55   0.5805]]

# [교차검증 요약 — 평균 ± 표준편차]
#                           mean     std
# Voting(baseline)        0.5915  0.0133
# Voting(balanced_tuned)  0.5915  0.0133
# RF(baseline)            0.5845  0.0126
# ET(baseline)            0.5674  0.0112

# ※ 평균이 가장 높으면서 표준편차도 작은 모델이 "이 특정 split에서 운이 좋았던 게 아니라 실제로 안정적으로 좋은" 모델입니다. 단일 test F1 순위와 이 순위가 다르면 후자를 더 신뢰하세요.

# ══════════════════════════════════════════════════════════════════════════
# PART F. 최종 모델 선정(수동) + 변수중요도
# ══════════════════════════════════════════════════════════════════════════

BEST_MODEL_NAME = 'AdaBoost'      # <- 선택지: 'DT','RF','ET','AdaBoost','XGBoost','LightGBM','CatBoost','Voting'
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
plt.title(f'{BEST_MODEL_NAME}({BEST_STATE}) — Confusion Matrix (가치/참여도 세그먼트)')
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
# PART G. 최종모델 테스트셋 예측결과 저장
#   [변경5] v7까지는 '모르겠다' 응답자(미지의 그룹)를 예측해서 저장했지만, 이번 타겟
#   (결제금액 x 이용시간)은 전원이 실측값을 갖고 있어 예측이 필요한 '미지의 그룹' 자체가
#   없다. 따라서 이 파트는 "테스트셋에 대한 예측 결과(실제값 vs 예측값 vs 예측확률)"를
#   저장하는 것으로 재정의한다 — 모델 산출물 감사(audit)·리포트용 자료로 활용.
#   신규 가입자처럼 결제/이용 이력이 아직 없는 사람에게 이 모델을 적용하면, 인구통계·
#   3대행동(전환의향/해지경험/구독피로도) 응답만으로 어떤 가치/참여도 세그먼트로 발전할지
#   조기 추정하는 용도로 쓸 수 있다.
# ══════════════════════════════════════════════════════════════════════════

test_pred_int = best_model.predict(test_x)
test_pred_code = pd.Series(test_pred_int).map(int_to_seg_code).reset_index(drop=True)
test_actual_code = test_y.map(int_to_seg_code).reset_index(drop=True)

df_test_result = pd.DataFrame({
    'actual_segment_code': test_actual_code,
    'actual_segment_label': test_actual_code.map(SEGMENT_LABELS),
    'predicted_segment_code': test_pred_code,
    'predicted_segment_label': test_pred_code.map(SEGMENT_LABELS),
})
df_test_result['일치여부'] = df_test_result['actual_segment_code'] == df_test_result['predicted_segment_code']

if hasattr(best_model, 'predict_proba'):
    proba = best_model.predict_proba(test_x)
    proba_cols = [f'{int_to_seg_code[i]}_prob' for i in range(proba.shape[1])]
    proba_df = pd.DataFrame(proba, columns=proba_cols).reset_index(drop=True)
    df_test_result = pd.concat([df_test_result, proba_df], axis=1)

print('\n===== 테스트셋 예측 결과 요약 =====')
print(f"전체 정확도: {df_test_result['일치여부'].mean()*100:.1f}%")
print('\n세그먼트별 실제 분포:')
print((df_test_result['actual_segment_code'].value_counts(normalize=True).sort_index() * 100).round(1))
print('\n세그먼트별 예측 분포:')
print((df_test_result['predicted_segment_code'].value_counts(normalize=True).sort_index() * 100).round(1))

df_test_result.to_csv('segment_test_predictions_value_engagement.csv', index=False, encoding='utf-8-sig')
print('\n[최종 저장 완료] segment_test_predictions_value_engagement.csv')
print('\n========== 파이프라인 종료 (가치/참여도 세그먼트 버전) ==========')

# ===== [PART F] 최종 선정 모델: AdaBoost (balanced_tuned) =====
# train macro F1: 0.5466 / test macro F1: 0.5205 / gap(과적합): 0.0261 / kappa: 0.3631

# Confusion Matrix:
#  [[785 288 258  18]
#  [ 92 376  35  98]
#  [262 128 267  89]
#  [ 36 184  59 351]]

# ===== 변수중요도 (원 변수 단위) =====
# 하루평균이용시간(주말)     0.510976
# 국가명              0.415666
# OTT이용빈도          0.010793
# 이용장소(주중)         0.008783
# 직업               0.006622
# 동반시청             0.005974
# 연령               0.005927
# 이용장소(주말)         0.005926
# 가구월평균소득_USD구간    0.005794
# 주이용기기(OTT한정)     0.005658
# 신규OTT등장시행동       0.005501
# 가구원수             0.004112
# OTT개수에대한생각       0.003344
# 자녀동거여부           0.003001
# 해지경험유무           0.001555
# 성별               0.000368
# dtype: float64

# ===== 테스트셋 예측 결과 요약 =====
# 전체 정확도: 53.5%

# 세그먼트별 실제 분포:
# actual_segment_code
# ALT_A    40.6
# ALT_B    18.1
# ALT_C    22.4
# ALT_D    18.9
# Name: proportion, dtype: float64

# 세그먼트별 예측 분포:
# predicted_segment_code
# ALT_A    35.3
# ALT_B    29.3
# ALT_C    18.6
# ALT_D    16.7
# Name: proportion, dtype: float64

# [최종 저장 완료] segment_test_predictions_value_engagement.csv

# ========== 파이프라인 종료 (가치/참여도 세그먼트 버전) ==========
