# -*- coding: utf-8 -*-
"""
OTT 고객 예측 v14 — 4개 단일축 타겟 x 국가명 포함/제외 8종 전면 비교

v12까지는 타겟마다 국가명 포함/제외 중 하나만 사전에 정해서(단발성 RF 테스트 기준으로)
고정해서 돌렸음. v12 실측(8모델+Voting+cv=5 교차검증까지 거친 결과, cv평균 기준) 요약:
  - 참여도(이용시간, 국가명 제외): RF(balanced_tuned) cv 0.7916 ± 0.0061
  - 이탈방어(해지경험, 국가명 포함): RF(balanced_tuned) cv 0.6941 ± 0.0043
  - 가치(결제금액, 국가명 포함):     RF(balanced_tuned) cv 0.7552 ± 0.0079
  - 시청형태(동반시청, 국가명 제외): Voting(baseline)   cv 0.7055 ± 0.0044
네 타겟 다 0.69~0.79로 준수하지만, "국가명을 넣었을 때/뺐을 때 실제로 얼마나 차이나는가"는
본격 파이프라인 급으로 검증된 적이 없었음(단발성 RF 1회 테스트가 근거의 전부였음).

v13 → v14 변경 사항 (모델 학습 자체는 손대지 않음 — F-1 요약 로직만 수정)
  [문제] v13의 PART F-1은 "국가명포함 변형의 1등 모델"과 "국가명제외 변형의 1등 모델"을
    비교했는데, 두 변형의 1등이 서로 다른 알고리즘(예: 포함=RF, 제외=LightGBM)일 수
    있어서 그 점수차가 "국가명 효과"인지 "모델 종류 차이"인지 뒤섞이는 혼입(confounding)
    문제가 있었음.
  [수정] PART F-1을 모델고정 페어비교로 재설계 — Voting을 제외한 7개 모델 x 2상태
    (baseline/balanced_tuned) = 14쌍을 "같은 모델" 기준으로 국가명포함 vs 제외 test F1을
    직접 비교. 타겟별로 "몇 %의 모델이 포함을 더 선호하는가(포함우세비율)"를 계산해서,
    국가명 효과가 특정 모델 하나의 우연이 아니라 여러 모델이 동의하는 진짜 효과인지 확인.
  [2단계 선정] 1단계: 페어비교(포함우세비율>0.5)로 국가명 포함여부를 먼저 결정.
    2단계: 그렇게 정해진 피처셋 안에서 cross_val_score 1위 모델(Voting 포함 가능)을 선정.
    → "국가명 넣을지"와 "어떤 모델 쓸지"를 분리된 두 단계로 결정.
  ※ 모델 재학습은 없음(이미 v13에서 8개 조합 다 돌려둔 summary_df/cv_summary를 재사용) —
    실행시간은 v13과 동일.

v14 구조 (참고 — v12와 동일한 4개 타겟)
  - 참여도(이용시간_이진): 국가명 제외 — 국가 무관 보편적 인게이지먼트 전략 근거
  - 시청형태(동반시청_이진): 국가명 제외 — 참여도와 함께 "국가무관" 그룹, 패밀리플랜·번들 전략 근거
  - 이탈방어(해지경험_이진): 국가명 포함 — 원래 프로젝트 취지(구독 이탈 행동분석)와 직결,
    국가명 영향이 약간 있음(-0.037)
  - 가치(결제금액_이진): 국가명 포함 — 국가별 가격/업셀 전략 근거, 국가명 영향이 가장 뚜렷(-0.050)
  - 8개 트리모델 + 소프트보팅 + cross_val_score(cv=5) 검증까지 v10과 동일 로직을
    재사용하되, 매번 복붙하지 않도록 run_full_pipeline() 함수로 일반화함(PART D 참고).
  - 네 타겟 다 실측 응답이 있는 변수라(모르겠다 같은 미지의 그룹 없음), '모르겠다' 분리
    로직은 v8부터 이어서 계속 없음.

※ 통계적 유의성에 대해: 표본이 14,000~16,600명 규모라 이 정도 데이터에서는 사실상 거의
  모든 연관성 검정이 p<0.001로 유의하게 나옵니다(표본이 크면 아주 작은 효과도 유의해짐).
  그래서 이 분석에서 "유의한가"의 진짜 의미는 p-value가 아니라 **효과크기(Cramér's V /
  Kruskal-Wallis ε², 실제 test F1)** 입니다 — 그 기준으로 네 타겟 모두 명확한 신호가
  있음을 이미 실측으로 확인했습니다(0.618~0.781). 다만 이건 "국가명 없이도 예측된다"는
  뜻이지 인과관계를 증명하는 건 아니라는 점은 보고서에 명시하는 게 좋습니다(관측연구의
  일반적 한계).

※ pip install scikit-learn xgboost lightgbm catboost matplotlib 필요
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Malgun Gothic'   # Windows 기본 한글 폰트 (한글 깨짐 방지)
plt.rcParams['axes.unicode_minus'] = False       # 마이너스 기호 깨짐 방지

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (f1_score, classification_report, confusion_matrix,
                              cohen_kappa_score, ConfusionMatrixDisplay,
                              matthews_corrcoef, balanced_accuracy_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# ══════════════════════════════════════════════════════════════════════════
# PART A. 데이터 로드 + 모순 응답 제거 + 결측치 처리 (3개 타겟 공통)
# ══════════════════════════════════════════════════════════════════════════

df = pd.read_csv('ott_clean_filtered.csv', encoding='cp949')

n_before = len(df)
contradiction_mask = (df['가구원수'] == '1명') & (df['자녀동거여부'] == '예')
n_contradiction = contradiction_mask.sum()
df = df[~contradiction_mask].reset_index(drop=True)
print(f'[데이터 정제] 모순 응답(가구원수=1명 & 자녀동거여부=예) {n_contradiction}건 '
      f'({n_contradiction/n_before*100:.2f}%) 제거 → {n_before} -> {len(df)}')

df['가구원수'] = df.groupby(['연령', '자녀동거여부'])['가구원수'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x)
if df['가구원수'].isnull().any():
    df['가구원수'] = df['가구원수'].fillna(df['가구원수'].mode().iloc[0])

df['가구월평균소득_USD구간'] = df.groupby('직업')['가구월평균소득_USD구간'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x)
if df['가구월평균소득_USD구간'].isnull().any():
    df['가구월평균소득_USD구간'] = df['가구월평균소득_USD구간'].fillna(df['가구월평균소득_USD구간'].mode().iloc[0])

df_clean = df.reset_index(drop=True)
print(f'전체 분석대상: {len(df_clean)}명 (세 타겟 모두 실측값 보유 — 모르겠다 분리 없음)')

# ══════════════════════════════════════════════════════════════════════════
# PART B. 4개 단일축 이진 타겟 정의
# ══════════════════════════════════════════════════════════════════════════

# ── B-1. 참여도(이용시간_이진) ───────────────────────────────────────────
TIME_HIGH_CATS = ['2시간~3시간 미만', '3시간~4시간 미만', '4시간~5시간 미만', '5시간~6시간', '6시간 이상']
df_clean['이용시간_이진'] = df_clean['하루평균이용시간(주중)'].apply(lambda x: 1 if x in TIME_HIGH_CATS else 0)

# ── B-2. 이탈방어(해지경험_이진) — 원래 프로젝트 취지(이탈행동분석)와 직결 ──
df_clean['해지_이진'] = df_clean['해지경험유무'].apply(lambda x: 1 if x == '예' else 0)

# ── B-3. 가치(결제_이진) — 국가별 가격전략 근거용 보조 분석 ────────────────
PAY_HIGH_CATS = ['USD 15-19', 'USD 20-29', 'USD 30이상']
df_clean['결제_이진'] = df_clean['OTT월지불금액_USD구간'].apply(lambda x: 1 if x in PAY_HIGH_CATS else 0)

# ── B-4. 시청형태(동반시청_이진) — 국가와 거의 무관, 패밀리플랜/번들 전략 근거 ──
df_clean['동반시청_이진'] = df_clean['동반시청'].apply(lambda x: 0 if x == '혼자' else 1)

print('\n=== 4개 타겟 분포 ===')
print('이용시간_이진(참여도):', (df_clean['이용시간_이진'].value_counts(normalize=True) * 100).round(1).to_dict())
print('해지_이진(이탈방어):  ', (df_clean['해지_이진'].value_counts(normalize=True) * 100).round(1).to_dict())
print('결제_이진(가치):      ', (df_clean['결제_이진'].value_counts(normalize=True) * 100).round(1).to_dict())
print('동반시청_이진(시청형태):', (df_clean['동반시청_이진'].value_counts(normalize=True) * 100).round(1).to_dict())


# ══════════════════════════════════════════════════════════════════════════
# PART C. 타겟 설정 + 국가명 포함/제외 피처셋 빌더
#   [v13→v14 변경] 이전엔 타겟마다 국가명 포함/제외 중 하나만 고정해서 썼는데, 이번엔
#   4개 타겟 x 2(포함/제외) = 8개 조합을 전부 본격 파이프라인(8모델+Voting+cv검증)으로
#   돌려서 "국가명이 실제로 얼마나 차이를 만드는가"를 제대로 검증한다.
# ══════════════════════════════════════════════════════════════════════════

ORDINAL_MAPS_FULL = {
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
                     '주이용기기(OTT한정)', '동반시청', '신규OTT등장시행동', '해지경험유무']


def build_feature_set(source_cols_to_exclude, include_country=True, label=''):
    exclude = list(source_cols_to_exclude)
    if not include_country:
        exclude.append('국가명')

    ordinal_cols = [c for c in ORDINAL_MAPS_FULL if c not in exclude]
    nominal_cols = [c for c in NOMINAL_COLS_FULL if c not in exclude]
    feature_cols = ordinal_cols + nominal_cols

    feature_raw = df_clean[feature_cols].copy()
    for col in ordinal_cols:
        order = ORDINAL_MAPS_FULL[col]
        mapping = {cat: i for i, cat in enumerate(order)}
        missing_cats = set(feature_raw[col].dropna().unique()) - set(mapping.keys())
        if missing_cats:
            raise ValueError(f'{col}: 매핑에 없는 카테고리 발견 -> {missing_cats}')
        feature_raw[col] = feature_raw[col].map(mapping).astype(int)

    feature_encoded = pd.get_dummies(feature_raw, columns=nominal_cols, prefix=nominal_cols)
    onehot_cols = [c for c in feature_encoded.columns if c not in ordinal_cols]
    feature_encoded[onehot_cols] = feature_encoded[onehot_cols].astype(int)

    print(f"[{label}] 피처 {feature_encoded.shape[1]}개 (국가명 {'포함' if include_country else '제외'}, "
          f"배제 원문항: {source_cols_to_exclude})")
    return feature_encoded.reset_index(drop=True)


# 4개 타겟 설정 — y컬럼 / 라벨생성 원문항 / 클래스이름 / 비즈니스가중치
TARGET_CONFIGS = {
    '참여도': {'y_col': '이용시간_이진', 'source_cols': ['하루평균이용시간(주중)'],
             'label_map': {0: '저이용', 1: '고이용'}, 'biz_weights': {0: 0.5, 1: 0.5}},
    '이탈방어': {'y_col': '해지_이진', 'source_cols': ['해지경험유무'],
              'label_map': {0: '해지경험없음', 1: '해지경험있음'}, 'biz_weights': {0: 0.35, 1: 0.65}},
    '가치': {'y_col': '결제_이진', 'source_cols': ['OTT월지불금액_USD구간'],
            'label_map': {0: '저결제', 1: '고결제'}, 'biz_weights': {0: 0.6, 1: 0.4}},
    '시청형태': {'y_col': '동반시청_이진', 'source_cols': ['동반시청'],
              'label_map': {0: '단독시청', 1: '공동시청'}, 'biz_weights': {0: 0.45, 1: 0.55}},
}

COUNTRY_VARIANTS = {'국가명포함': True, '국가명제외': False}
# PART D. 재사용 가능한 전체 모델링 파이프라인 함수
#   8개 트리모델(class_weight 그리드옵션 포함) + 가중 소프트보팅 + cross_val_score(cv=5)
#   검증까지 한 번에 수행. v8~v10에서 세그먼트가 바뀔 때마다 코드를 통째로 복붙하던 것을
#   함수화해서, 이번 v11의 3개 타겟(참여도/이탈방어/가치)에 동일 로직을 재사용한다.
# ══════════════════════════════════════════════════════════════════════════


class SoftVotingEnsemble:
    """이미 학습된 모델들의 predict_proba를 평균내는 경량 소프트보팅 래퍼(재학습 없음).
    weights를 주면 가중평균, None이면 단순평균."""

    def __init__(self, fitted_models, names, weights=None):
        self.fitted_models = fitted_models
        self.names = names
        self.weights = weights

    def predict_proba(self, X):
        probas = [m.predict_proba(X) for m in self.fitted_models]
        return np.average(probas, axis=0, weights=self.weights)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


class SoftVotingEnsembleCV(BaseEstimator, ClassifierMixin):
    """SoftVotingEnsemble의 sklearn 호환판 — cross_val_score/clone에서 매 폴드 재학습용."""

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


def run_full_pipeline(target_name, X, y, label_map, biz_weights):
    """
    target_name : 출력용 이름 (예: '참여도')
    X, y        : 피처/타겟 (y는 0/1 정수)
    label_map   : {0: '저이용', 1: '고이용'} 같은 클래스 이름 매핑
    biz_weights : {0: 0.4, 1: 0.6} 같은 비즈니스 가중치(합 1) — 없으면 None(=균등)
    반환: dict(results=, summary_df=, cv_summary=, train_x=, test_x=, train_y=, test_y=, label_names=, label_order=)
    """
    print('\n' + '#' * 74)
    print(f'#  [{target_name}] 파이프라인 시작 — 피처 {X.shape[1]}개, 표본 {len(X)}건')
    print('#' * 74)

    label_order = sorted(y.unique())
    label_names = [f'{i}({label_map[i]})' for i in label_order]

    train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    sw_train = compute_sample_weight('balanced', train_y)

    if biz_weights is None:
        biz_weight_vec = [1.0 / len(label_order)] * len(label_order)
    else:
        biz_weight_vec = [biz_weights[i] for i in label_order]

    def business_weighted_f1(y_true, y_pred):
        per_class_f1 = f1_score(y_true, y_pred, average=None, labels=label_order)
        return float(np.dot(per_class_f1, biz_weight_vec))

    def evaluate(model):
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
                if proba_test.shape[1] == 2:
                    roc_auc = roc_auc_score(test_y, proba_test[:, 1])
                else:
                    roc_auc = roc_auc_score(test_y, proba_test, multi_class='ovr', average='macro', labels=label_order)
            except Exception:
                pass
        return {'f1_train': f1_train, 'f1_test': f1_test, 'gap': f1_train - f1_test, 'kappa': kappa,
                'mcc': mcc, 'balanced_acc': balanced_acc, 'roc_auc': roc_auc,
                'biz_f1_train': biz_f1_train, 'biz_f1_test': biz_f1_test, 'pred_test': pred_test}

    results = {}

    # ── DT ───────────────────────────────────────────────────────────────
    dt_base = DecisionTreeClassifier(random_state=42)
    dt_base.fit(train_x, train_y)
    m = evaluate(dt_base)
    print(f"[DT-기본] test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")
    dt_params = {'max_depth': [3, 4, 5, 6, 8, 10], 'min_samples_leaf': [1, 5, 20, 50, 100],
                 'min_samples_split': [2, 10, 40, 100]}
    grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42, class_weight='balanced'),
                            dt_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_dt.fit(train_x, train_y)
    m2 = evaluate(grid_dt.best_estimator_)
    print(f"[DT-튜닝] best {grid_dt.best_params_} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")
    results['DT'] = {'baseline': (dt_base, m), 'balanced_tuned': (grid_dt.best_estimator_, m2)}

    # ── RF ───────────────────────────────────────────────────────────────
    rf_base = RandomForestClassifier(random_state=42)
    rf_base.fit(train_x, train_y)
    m = evaluate(rf_base)
    print(f"[RF-기본] test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")
    rf_params = {'n_estimators': [200, 400], 'max_depth': [6, 8, 10, None],
                 'min_samples_leaf': [1, 5, 10, 20, 50], 'max_features': ['sqrt', 'log2'],
                 'class_weight': [None, 'balanced_subsample']}
    grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_rf.fit(train_x, train_y)
    m2 = evaluate(grid_rf.best_estimator_)
    print(f"[RF-튜닝] best {grid_rf.best_params_} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")
    results['RF'] = {'baseline': (rf_base, m), 'balanced_tuned': (grid_rf.best_estimator_, m2)}

    # ── ET ───────────────────────────────────────────────────────────────
    et_base = ExtraTreesClassifier(random_state=42)
    et_base.fit(train_x, train_y)
    m = evaluate(et_base)
    print(f"[ET-기본] test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")
    et_params = {'n_estimators': [200, 400], 'max_depth': [6, 8, 10, None],
                 'min_samples_leaf': [1, 5, 10, 20, 50], 'max_features': ['sqrt', 'log2'],
                 'class_weight': [None, 'balanced_subsample']}
    grid_et = GridSearchCV(ExtraTreesClassifier(random_state=42), et_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_et.fit(train_x, train_y)
    m2 = evaluate(grid_et.best_estimator_)
    print(f"[ET-튜닝] best {grid_et.best_params_} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")
    results['ET'] = {'baseline': (et_base, m), 'balanced_tuned': (grid_et.best_estimator_, m2)}

    # ── AdaBoost ─────────────────────────────────────────────────────────
    ada_base = AdaBoostClassifier(random_state=42)
    ada_base.fit(train_x, train_y)
    m = evaluate(ada_base)
    print(f"[AdaBoost-기본] test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")
    ada_base_estimator = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    ada_params = {'estimator__max_depth': [3, 4, 5], 'n_estimators': [100, 200, 300],
                  'learning_rate': [0.05, 0.1, 0.5, 1.0]}
    grid_ada = GridSearchCV(AdaBoostClassifier(estimator=ada_base_estimator, random_state=42),
                             ada_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_ada.fit(train_x, train_y)
    m2 = evaluate(grid_ada.best_estimator_)
    n_used = len(grid_ada.best_estimator_.estimators_)
    print(f"[AdaBoost-튜닝] best {grid_ada.best_params_} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f} "
          f"/ 실제 학습기 수 {n_used}/{grid_ada.best_params_['n_estimators']}")
    results['AdaBoost'] = {'baseline': (ada_base, m), 'balanced_tuned': (grid_ada.best_estimator_, m2)}

    # ── XGBoost (sample_weight 적용/미적용 중 더 나은 쪽 채택) ─────────────
    xgb_base = xgb.XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=1)
    xgb_base.fit(train_x, train_y)
    m = evaluate(xgb_base)
    print(f"[XGBoost-기본] test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")
    xgb_params = {'n_estimators': [150, 250], 'max_depth': [4, 6], 'learning_rate': [0.05, 0.1],
                  'min_child_weight': [1, 5]}
    grid_xgb_w = GridSearchCV(xgb.XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=1,
                               subsample=0.85, colsample_bytree=0.85, reg_lambda=5),
                               xgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_xgb_w.fit(train_x, train_y, sample_weight=sw_train)
    m_w = evaluate(grid_xgb_w.best_estimator_)
    grid_xgb_p = GridSearchCV(xgb.XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=1,
                               subsample=0.85, colsample_bytree=0.85, reg_lambda=5),
                               xgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_xgb_p.fit(train_x, train_y)
    m_p = evaluate(grid_xgb_p.best_estimator_)
    if m_w['f1_test'] >= m_p['f1_test']:
        grid_xgb, m2 = grid_xgb_w, m_w
        print(f"[XGBoost-튜닝] sample_weight 적용 채택 (test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f})")
    else:
        grid_xgb, m2 = grid_xgb_p, m_p
        print(f"[XGBoost-튜닝] sample_weight 미적용 채택 (test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f})")
    results['XGBoost'] = {'baseline': (xgb_base, m), 'balanced_tuned': (grid_xgb.best_estimator_, m2)}

    # ── LightGBM ─────────────────────────────────────────────────────────
    lgb_base = lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=1)
    lgb_base.fit(train_x, train_y)
    m = evaluate(lgb_base)
    print(f"[LightGBM-기본] test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")
    lgb_params = {'n_estimators': [200, 300], 'num_leaves': [15, 31],
                  'min_child_samples': [50, 100, 150, 200], 'class_weight': [None, 'balanced']}
    grid_lgb = GridSearchCV(lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=1, learning_rate=0.05),
                             lgb_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_lgb.fit(train_x, train_y)
    m2 = evaluate(grid_lgb.best_estimator_)
    print(f"[LightGBM-튜닝] best {grid_lgb.best_params_} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")
    results['LightGBM'] = {'baseline': (lgb_base, m), 'balanced_tuned': (grid_lgb.best_estimator_, m2)}

    # ── CatBoost ─────────────────────────────────────────────────────────
    cat_base = CatBoostClassifier(random_state=42, verbose=0, thread_count=1)
    cat_base.fit(train_x, train_y)
    m = evaluate(cat_base)
    print(f"[CatBoost-기본] test F1: {m['f1_test']:.4f} / gap: {m['gap']:.4f}")
    cat_params = {'iterations': [200, 300], 'depth': [4, 6, 8], 'learning_rate': [0.05, 0.1],
                  'auto_class_weights': [None, 'Balanced']}
    grid_cat = GridSearchCV(CatBoostClassifier(random_state=42, verbose=0, thread_count=1, l2_leaf_reg=5),
                             cat_params, cv=3, scoring='f1_macro', n_jobs=-1)
    grid_cat.fit(train_x, train_y)
    m2 = evaluate(grid_cat.best_estimator_)
    print(f"[CatBoost-튜닝] best {grid_cat.best_params_} / test F1: {m2['f1_test']:.4f} / gap: {m2['gap']:.4f}")
    results['CatBoost'] = {'baseline': (cat_base, m), 'balanced_tuned': (grid_cat.best_estimator_, m2)}

    # ── Voting (가중평균, 멤버별 baseline/balanced_tuned 중 더 나은 쪽 자동선택) ─
    voting_members = ['RF', 'LightGBM', 'XGBoost', 'CatBoost']

    def pick_best_state(name):
        st = results[name]
        return 'baseline' if st['baseline'][1]['f1_test'] >= st['balanced_tuned'][1]['f1_test'] else 'balanced_tuned'

    member_states = {nm: pick_best_state(nm) for nm in voting_members}
    for nm, st in member_states.items():
        print(f"[Voting] {nm}: '{st}' 채택 (test F1 {results[nm][st][1]['f1_test']:.4f})")
    member_f1s = {nm: results[nm][member_states[nm]][1]['f1_test'] for nm in voting_members}
    _tot = sum(member_f1s.values())
    member_weights = {nm: v / _tot for nm, v in member_f1s.items()}
    member_models = [results[nm][member_states[nm]][0] for nm in voting_members]
    weight_vec = [member_weights[nm] for nm in voting_members]

    voting_clf = SoftVotingEnsemble(member_models, voting_members, weights=weight_vec)
    m_vote = evaluate(voting_clf)
    voting_clf_equal = SoftVotingEnsemble(member_models, voting_members, weights=None)
    m_vote_eq = evaluate(voting_clf_equal)
    if m_vote_eq['f1_test'] > m_vote['f1_test']:
        voting_clf, m_vote = voting_clf_equal, m_vote_eq
        print(f"[Voting] 단순평균 채택 (test F1: {m_vote['f1_test']:.4f})")
    else:
        print(f"[Voting] 가중평균 채택 (test F1: {m_vote['f1_test']:.4f})")
    results['Voting'] = {'baseline': (voting_clf, m_vote), 'balanced_tuned': (voting_clf, m_vote)}

    # ── 종합 비교표 ──────────────────────────────────────────────────────
    summary_rows = []
    for name, states in results.items():
        for state_name, (model, m) in states.items():
            summary_rows.append({'model': name, '상태': state_name, 'train_f1': m['f1_train'],
                                  'test_f1': m['f1_test'], 'gap': m['gap'], 'kappa': m['kappa'],
                                  'mcc': m['mcc'], 'balanced_acc': m['balanced_acc'],
                                  'roc_auc': m['roc_auc'], 'biz_f1': m['biz_f1_test']})
    summary_df = pd.DataFrame(summary_rows).set_index(['model', '상태'])
    print(f'\n[{target_name}] 종합 비교표')
    print(summary_df.round(4))

    # ── 상위 4개 cross_val_score(cv=5) 검증 (중복 모델 제외하고 뽑음) ───────
    dedup = summary_df.reset_index().drop_duplicates(subset=['test_f1'])
    top4 = dedup.sort_values('test_f1', ascending=False).head(4).set_index(['model', '상태'])
    print(f'\n[{target_name}] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):')
    print(top4[['test_f1']].round(4))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = {}
    for (name, state) in top4.index:
        if name == 'Voting':
            estimator = SoftVotingEnsembleCV(
                estimators=[clone(results[nm][member_states[nm]][0]) for nm in voting_members],
                names=voting_members, weights=weight_vec)
        else:
            estimator = results[name][state][0]
        try:
            scores = cross_val_score(estimator, X, y, cv=skf, scoring='f1_macro', n_jobs=-1)
            cv_rows[f'{name}({state})'] = scores
            print(f"  {name}({state}): {scores.mean():.4f} ± {scores.std():.4f}")
        except Exception as e:
            print(f"  {name}({state}): 실패 — {e}")
    cv_summary = pd.DataFrame({k: pd.Series(v) for k, v in cv_rows.items()}).agg(['mean', 'std']).T
    cv_summary = cv_summary.sort_values('mean', ascending=False)
    print(f'\n[{target_name}] 교차검증 요약')
    print(cv_summary.round(4))

    return {'results': results, 'summary_df': summary_df, 'cv_summary': cv_summary,
            'train_x': train_x, 'test_x': test_x, 'train_y': train_y, 'test_y': test_y,
            'label_names': label_names, 'label_order': label_order, 'member_states': member_states,
            'weight_vec': weight_vec, 'voting_members': voting_members}


# ══════════════════════════════════════════════════════════════════════════
# PART E. 4개 타겟 x 2(국가명 포함/제외) = 8개 파이프라인 실행
# ══════════════════════════════════════════════════════════════════════════

ALL_PIPELINES = {}
for target_name, cfg in TARGET_CONFIGS.items():
    y = df_clean[cfg['y_col']].reset_index(drop=True)
    for variant_name, include_country in COUNTRY_VARIANTS.items():
        run_label = f'{target_name}-{variant_name}'
        X = build_feature_set(cfg['source_cols'], include_country=include_country, label=run_label)
        ALL_PIPELINES[(target_name, variant_name)] = run_full_pipeline(
            run_label, X, y, cfg['label_map'], cfg['biz_weights'])

# [데이터 정제] 모순 응답(가구원수=1명 & 자녀동거여부=예) 116건 (0.69%) 제거 → 16743 -> 16627
# 전체 분석대상: 16627명 (세 타겟 모두 실측값 보유 — 모르겠다 분리 없음)

# === 4개 타겟 분포 ===
# 이용시간_이진(참여도): {1: 63.0, 0: 37.0}
# 해지_이진(이탈방어):   {1: 53.4, 0: 46.6}
# 결제_이진(가치):       {1: 58.6, 0: 41.4}
# 동반시청_이진(시청형태): {1: 54.2, 0: 45.8}
# [참여도-국가명포함] 피처 61개 (국가명 포함, 배제 원문항: ['하루평균이용시간(주중)'])

# ##########################################################################
# #  [참여도-국가명포함] 파이프라인 시작 — 피처 61개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.7421 / gap: 0.2573
# [DT-튜닝] best {'max_depth': 10, 'min_samples_leaf': 50, 'min_samples_split': 2} / test F1: 0.7734 / gap: 0.0126
# [RF-기본] test F1: 0.7994 / gap: 0.1999
# [RF-튜닝] best {'class_weight': None, 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.7994 / gap: 0.1999
# [ET-기본] test F1: 0.7914 / gap: 0.2079
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 400} / test F1: 0.7874 / gap: 0.0878
# [AdaBoost-기본] test F1: 0.7849 / gap: 0.0030
# [AdaBoost-튜닝] best {'estimator__max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 100} / test F1: 0.7803 / gap: 0.0148 / 실제 학습기 수 35/100
# [XGBoost-기본] test F1: 0.7989 / gap: 0.1074
# [XGBoost-튜닝] sample_weight 미적용 채택 (test F1: 0.7951 / gap: 0.0845)
# [LightGBM-기본] test F1: 0.7872 / gap: 0.0501
# [LightGBM-튜닝] best {'class_weight': 'balanced', 'min_child_samples': 50, 'n_estimators': 300, 'num_leaves': 15} / test F1: 0.7855 / gap: 0.0318
# [CatBoost-기본] test F1: 0.7964 / gap: 0.0724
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
#  0.78776228 0.79120517 0.79029582 0.79225454 0.79096733 0.79403831
#  0.79197187 0.79445403 0.79649269 0.79517307 0.79860398 0.79584439]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.05} / test F1: 0.7984 / gap: 0.0722
# [Voting] RF: 'balanced_tuned' 채택 (test F1 0.7994)
# [Voting] LightGBM: 'baseline' 채택 (test F1 0.7872)
# [Voting] XGBoost: 'baseline' 채택 (test F1 0.7989)
# [Voting] CatBoost: 'balanced_tuned' 채택 (test F1 0.7984)
# [Voting] 가중평균 채택 (test F1: 0.8010)

# [참여도-국가명포함] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9994   0.7421  ...   0.7430  0.7421
#          balanced_tuned    0.7861   0.7734  ...   0.8691  0.7734
# RF       baseline          0.9994   0.7994  ...   0.8960  0.7994
#          balanced_tuned    0.9994   0.7994  ...   0.8966  0.7994
# ET       baseline          0.9994   0.7914  ...   0.8871  0.7914
#          balanced_tuned    0.8751   0.7874  ...   0.8808  0.7874
# AdaBoost baseline          0.7880   0.7849  ...   0.8744  0.7849
#          balanced_tuned    0.7951   0.7803  ...   0.8754  0.7803
# XGBoost  baseline          0.9063   0.7989  ...   0.8839  0.7989
#          balanced_tuned    0.8796   0.7951  ...   0.8867  0.7951
# LightGBM baseline          0.8374   0.7872  ...   0.8859  0.7872
#          balanced_tuned    0.8173   0.7855  ...   0.8828  0.7855
# CatBoost baseline          0.8688   0.7964  ...   0.8890  0.7964
#          balanced_tuned    0.8705   0.7984  ...   0.8911  0.7984
# Voting   baseline          0.9269   0.8010  ...   0.8946  0.8010
#          balanced_tuned    0.9269   0.8010  ...   0.8946  0.8010

# [16 rows x 8 columns]

# [참여도-국가명포함] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                         test_f1
# model   상태                     
# Voting  baseline         0.8010
# RF      balanced_tuned   0.7994
#         baseline         0.7994
# XGBoost baseline         0.7989
#   Voting(baseline): 0.8033 ± 0.0069
#   RF(balanced_tuned): 0.8020 ± 0.0062
#   RF(baseline): 0.8025 ± 0.0071
#   XGBoost(baseline): 0.7900 ± 0.0083

# [참여도-국가명포함] 교차검증 요약
#                       mean     std
# Voting(baseline)    0.8033  0.0077
# RF(baseline)        0.8025  0.0080
# RF(balanced_tuned)  0.8020  0.0070
# XGBoost(baseline)   0.7900  0.0093
# [참여도-국가명제외] 피처 50개 (국가명 제외, 배제 원문항: ['하루평균이용시간(주중)'])

# ##########################################################################
# #  [참여도-국가명제외] 파이프라인 시작 — 피처 50개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.7386 / gap: 0.2607
# [DT-튜닝] best {'max_depth': 10, 'min_samples_leaf': 20, 'min_samples_split': 100} / test F1: 0.7668 / gap: 0.0191
# [RF-기본] test F1: 0.7932 / gap: 0.2061
# [RF-튜닝] best {'class_weight': None, 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.7944 / gap: 0.2049
# [ET-기본] test F1: 0.7755 / gap: 0.2238
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 200} / test F1: 0.7793 / gap: 0.0994
# [AdaBoost-기본] test F1: 0.7649 / gap: 0.0005
# [AdaBoost-튜닝] best {'estimator__max_depth': 5, 'learning_rate': 0.5, 'n_estimators': 100} / test F1: 0.7722 / gap: -0.0009 / 실제 학습기 수 7/100
# [XGBoost-기본] test F1: 0.7779 / gap: 0.1157
# [XGBoost-튜닝] sample_weight 미적용 채택 (test F1: 0.7854 / gap: 0.0819)
# [LightGBM-기본] test F1: 0.7803 / gap: 0.0505
# [LightGBM-튜닝] best {'class_weight': None, 'min_child_samples': 100, 'n_estimators': 300, 'num_leaves': 31} / test F1: 0.7831 / gap: 0.0512
# [CatBoost-기본] test F1: 0.7857 / gap: 0.0731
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
#  0.77364779 0.7787101  0.77754852 0.77841125 0.77631122 0.77683862
#  0.77850348 0.77803072 0.78073747 0.78088568 0.78255962 0.78187016]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.05} / test F1: 0.7848 / gap: 0.0745
# [Voting] RF: 'balanced_tuned' 채택 (test F1 0.7944)
# [Voting] LightGBM: 'balanced_tuned' 채택 (test F1 0.7831)
# [Voting] XGBoost: 'balanced_tuned' 채택 (test F1 0.7854)
# [Voting] CatBoost: 'baseline' 채택 (test F1 0.7857)
# [Voting] 가중평균 채택 (test F1: 0.7933)

# [참여도-국가명제외] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9993   0.7386  ...   0.7399  0.7386
#          balanced_tuned    0.7859   0.7668  ...   0.8551  0.7668
# RF       baseline          0.9993   0.7932  ...   0.8820  0.7932
#          balanced_tuned    0.9993   0.7944  ...   0.8853  0.7944
# ET       baseline          0.9993   0.7755  ...   0.8722  0.7755
#          balanced_tuned    0.8787   0.7793  ...   0.8724  0.7793
# AdaBoost baseline          0.7654   0.7649  ...   0.8623  0.7649
#          balanced_tuned    0.7713   0.7722  ...   0.8601  0.7722
# XGBoost  baseline          0.8936   0.7779  ...   0.8703  0.7779
#          balanced_tuned    0.8673   0.7854  ...   0.8767  0.7854
# LightGBM baseline          0.8308   0.7803  ...   0.8753  0.7803
#          balanced_tuned    0.8343   0.7831  ...   0.8761  0.7831
# CatBoost baseline          0.8587   0.7857  ...   0.8792  0.7857
#          balanced_tuned    0.8593   0.7848  ...   0.8790  0.7848
# Voting   baseline          0.9080   0.7933  ...   0.8841  0.7933
#          balanced_tuned    0.9080   0.7933  ...   0.8841  0.7933

# [16 rows x 8 columns]

# [참여도-국가명제외] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                          test_f1
# model    상태                     
# RF       balanced_tuned   0.7944
# Voting   baseline         0.7933
# RF       baseline         0.7932
# CatBoost baseline         0.7857
#   RF(balanced_tuned): 0.7916 ± 0.0055
#   Voting(baseline): 0.7914 ± 0.0056
#   RF(baseline): 0.7888 ± 0.0078
#   CatBoost(baseline): 0.7841 ± 0.0056

# [참여도-국가명제외] 교차검증 요약
#                       mean     std
# RF(balanced_tuned)  0.7916  0.0061
# Voting(baseline)    0.7914  0.0063
# RF(baseline)        0.7888  0.0088
# CatBoost(baseline)  0.7841  0.0063
# [이탈방어-국가명포함] 피처 60개 (국가명 포함, 배제 원문항: ['해지경험유무'])

# ##########################################################################
# #  [이탈방어-국가명포함] 파이프라인 시작 — 피처 60개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.6174 / gap: 0.3822
# [DT-튜닝] best {'max_depth': 8, 'min_samples_leaf': 100, 'min_samples_split': 2} / test F1: 0.6327 / gap: 0.0104
# [RF-기본] test F1: 0.7074 / gap: 0.2922
# [RF-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.6999 / gap: 0.2998
# [ET-기본] test F1: 0.6948 / gap: 0.3049
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 200} / test F1: 0.6886 / gap: 0.1367
# [AdaBoost-기본] test F1: 0.6592 / gap: -0.0085
# [AdaBoost-튜닝] best {'estimator__max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 100} / test F1: 0.6600 / gap: 0.0024 / 실제 학습기 수 50/100
# [XGBoost-기본] test F1: 0.6837 / gap: 0.1648
# [XGBoost-튜닝] sample_weight 적용 채택 (test F1: 0.6784 / gap: 0.0959)
# [LightGBM-기본] test F1: 0.6697 / gap: 0.0666
# [LightGBM-튜닝] best {'class_weight': None, 'min_child_samples': 150, 'n_estimators': 200, 'num_leaves': 31} / test F1: 0.6730 / gap: 0.0451
# [CatBoost-기본] test F1: 0.6862 / gap: 0.1087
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
#  0.65589805 0.65404382 0.65924004 0.65465265 0.66349724 0.66432699
#  0.66424182 0.66025983 0.66635891 0.66763163 0.66987645 0.66939282]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.05} / test F1: 0.6899 / gap: 0.1236
# [Voting] RF: 'baseline' 채택 (test F1 0.7074)
# [Voting] LightGBM: 'balanced_tuned' 채택 (test F1 0.6730)
# [Voting] XGBoost: 'baseline' 채택 (test F1 0.6837)
# [Voting] CatBoost: 'balanced_tuned' 채택 (test F1 0.6899)
# [Voting] 가중평균 채택 (test F1: 0.6997)

# [이탈방어-국가명포함] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9996   0.6174  ...   0.6176  0.6256
#          balanced_tuned    0.6431   0.6327  ...   0.6885  0.6266
# RF       baseline          0.9996   0.7074  ...   0.7789  0.7172
#          balanced_tuned    0.9996   0.6999  ...   0.7828  0.7106
# ET       baseline          0.9996   0.6948  ...   0.7734  0.7048
#          balanced_tuned    0.8253   0.6886  ...   0.7494  0.6956
# AdaBoost baseline          0.6507   0.6592  ...   0.7157  0.6686
#          balanced_tuned    0.6623   0.6600  ...   0.7175  0.6628
# XGBoost  baseline          0.8485   0.6837  ...   0.7377  0.6925
#          balanced_tuned    0.7742   0.6784  ...   0.7441  0.6833
# LightGBM baseline          0.7363   0.6697  ...   0.7326  0.6807
#          balanced_tuned    0.7181   0.6730  ...   0.7354  0.6840
# CatBoost baseline          0.7949   0.6862  ...   0.7524  0.6962
#          balanced_tuned    0.8135   0.6899  ...   0.7540  0.6953
# Voting   baseline          0.9168   0.6997  ...   0.7665  0.7086
#          balanced_tuned    0.9168   0.6997  ...   0.7665  0.7086

# [16 rows x 8 columns]

# [이탈방어-국가명포함] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                        test_f1
# model  상태                     
# RF     baseline         0.7074
#        balanced_tuned   0.6999
# Voting baseline         0.6997
# ET     baseline         0.6948
#   RF(baseline): 0.6910 ± 0.0050
#   RF(balanced_tuned): 0.6941 ± 0.0038
#   Voting(baseline): 0.6872 ± 0.0035
#   ET(baseline): 0.6856 ± 0.0029

# [이탈방어-국가명포함] 교차검증 요약
#                       mean     std
# RF(balanced_tuned)  0.6941  0.0043
# RF(baseline)        0.6910  0.0056
# Voting(baseline)    0.6872  0.0039
# ET(baseline)        0.6856  0.0032
# [이탈방어-국가명제외] 피처 49개 (국가명 제외, 배제 원문항: ['해지경험유무'])

# ##########################################################################
# #  [이탈방어-국가명제외] 파이프라인 시작 — 피처 49개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.6088 / gap: 0.3907
# [DT-튜닝] best {'max_depth': 4, 'min_samples_leaf': 50, 'min_samples_split': 2} / test F1: 0.6151 / gap: -0.0092
# [RF-기본] test F1: 0.6711 / gap: 0.3284
# [RF-튜닝] best {'class_weight': None, 'max_depth': None, 'max_features': 'log2', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.6737 / gap: 0.3258
# [ET-기본] test F1: 0.6574 / gap: 0.3421
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.6687 / gap: 0.3308
# [AdaBoost-기본] test F1: 0.6196 / gap: -0.0052
# [AdaBoost-튜닝] best {'estimator__max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 100} / test F1: 0.6209 / gap: 0.0054 / 실제 학습기 수 42/100
# [XGBoost-기본] test F1: 0.6529 / gap: 0.1835
# [XGBoost-튜닝] sample_weight 적용 채택 (test F1: 0.6552 / gap: 0.0976)
# [LightGBM-기본] test F1: 0.6522 / gap: 0.0734
# [LightGBM-튜닝] best {'class_weight': None, 'min_child_samples': 50, 'n_estimators': 300, 'num_leaves': 31} / test F1: 0.6506 / gap: 0.0939
# [CatBoost-기본] test F1: 0.6506 / gap: 0.1180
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
#  0.62174109 0.62214801 0.62236343 0.62381226 0.62726422 0.62825942
#  0.63008525 0.62814661 0.63319653 0.63553639 0.63255705 0.63870514]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.1} / test F1: 0.6691 / gap: 0.2028
# [Voting] RF: 'balanced_tuned' 채택 (test F1 0.6737)
# [Voting] LightGBM: 'baseline' 채택 (test F1 0.6522)
# [Voting] XGBoost: 'balanced_tuned' 채택 (test F1 0.6552)
# [Voting] CatBoost: 'balanced_tuned' 채택 (test F1 0.6691)
# [Voting] 가중평균 채택 (test F1: 0.6811)

# [이탈방어-국가명제외] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9995   0.6088  ...   0.6088  0.6162
#          balanced_tuned    0.6059   0.6151  ...   0.6474  0.6138
# RF       baseline          0.9995   0.6711  ...   0.7457  0.6805
#          balanced_tuned    0.9995   0.6737  ...   0.7473  0.6845
# ET       baseline          0.9995   0.6574  ...   0.7298  0.6677
#          balanced_tuned    0.9995   0.6687  ...   0.7346  0.6794
# AdaBoost baseline          0.6144   0.6196  ...   0.6705  0.6333
#          balanced_tuned    0.6263   0.6209  ...   0.6744  0.6210
# XGBoost  baseline          0.8364   0.6529  ...   0.7087  0.6618
#          balanced_tuned    0.7528   0.6552  ...   0.7078  0.6580
# LightGBM baseline          0.7255   0.6522  ...   0.7051  0.6618
#          balanced_tuned    0.7445   0.6506  ...   0.7041  0.6608
# CatBoost baseline          0.7686   0.6506  ...   0.7106  0.6604
#          balanced_tuned    0.8718   0.6691  ...   0.7188  0.6740
# Voting   baseline          0.9288   0.6811  ...   0.7370  0.6874
#          balanced_tuned    0.9288   0.6811  ...   0.7370  0.6874

# [16 rows x 8 columns]

# [이탈방어-국가명제외] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                          test_f1
# model    상태                     
# Voting   baseline         0.6811
# RF       balanced_tuned   0.6737
#          baseline         0.6711
# CatBoost balanced_tuned   0.6691
#   Voting(baseline): 0.6592 ± 0.0109
#   RF(balanced_tuned): 0.6617 ± 0.0076
#   RF(baseline): 0.6598 ± 0.0088
#   CatBoost(balanced_tuned): 0.6456 ± 0.0091

# [이탈방어-국가명제외] 교차검증 요약
#                             mean     std
# RF(balanced_tuned)        0.6617  0.0085
# RF(baseline)              0.6598  0.0099
# Voting(baseline)          0.6592  0.0122
# CatBoost(balanced_tuned)  0.6456  0.0101
# [가치-국가명포함] 피처 61개 (국가명 포함, 배제 원문항: ['OTT월지불금액_USD구간'])

# ##########################################################################
# #  [가치-국가명포함] 파이프라인 시작 — 피처 61개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.6876 / gap: 0.3116
# [DT-튜닝] best {'max_depth': 10, 'min_samples_leaf': 100, 'min_samples_split': 2} / test F1: 0.6833 / gap: 0.0218
# [RF-기본] test F1: 0.7477 / gap: 0.2515
# [RF-튜닝] best {'class_weight': None, 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.7489 / gap: 0.2504
# [ET-기본] test F1: 0.7379 / gap: 0.2613
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 200} / test F1: 0.7445 / gap: 0.2548
# [AdaBoost-기본] test F1: 0.6456 / gap: 0.0204
# [AdaBoost-튜닝] best {'estimator__max_depth': 5, 'learning_rate': 0.05, 'n_estimators': 200} / test F1: 0.6917 / gap: 0.0244 / 실제 학습기 수 69/200
# [XGBoost-기본] test F1: 0.7257 / gap: 0.1483
# [XGBoost-튜닝] sample_weight 적용 채택 (test F1: 0.7270 / gap: 0.0783)
# [LightGBM-기본] test F1: 0.7130 / gap: 0.0746
# [LightGBM-튜닝] best {'class_weight': 'balanced', 'min_child_samples': 50, 'n_estimators': 200, 'num_leaves': 31} / test F1: 0.7277 / gap: 0.0607
# [CatBoost-기본] test F1: 0.7181 / gap: 0.1123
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
#  0.71532725 0.72109404 0.71974402 0.72135702 0.72060789 0.72310319
#  0.7254836  0.72595047 0.72861039 0.73037157 0.73332146 0.72705291]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.05} / test F1: 0.7408 / gap: 0.1139
# [Voting] RF: 'balanced_tuned' 채택 (test F1 0.7489)
# [Voting] LightGBM: 'balanced_tuned' 채택 (test F1 0.7277)
# [Voting] XGBoost: 'balanced_tuned' 채택 (test F1 0.7270)
# [Voting] CatBoost: 'balanced_tuned' 채택 (test F1 0.7408)
# [Voting] 가중평균 채택 (test F1: 0.7509)

# [가치-국가명포함] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9992   0.6876  ...   0.6879  0.6768
#          balanced_tuned    0.7051   0.6833  ...   0.7591  0.6717
# RF       baseline          0.9992   0.7477  ...   0.8354  0.7339
#          balanced_tuned    0.9992   0.7489  ...   0.8373  0.7348
# ET       baseline          0.9992   0.7379  ...   0.8307  0.7244
#          balanced_tuned    0.9992   0.7445  ...   0.8318  0.7307
# AdaBoost baseline          0.6660   0.6456  ...   0.7490  0.6204
#          balanced_tuned    0.7161   0.6917  ...   0.7736  0.6782
# XGBoost  baseline          0.8739   0.7257  ...   0.8013  0.7112
#          balanced_tuned    0.8052   0.7270  ...   0.8032  0.7165
# LightGBM baseline          0.7875   0.7130  ...   0.8024  0.6966
#          balanced_tuned    0.7884   0.7277  ...   0.8023  0.7174
# CatBoost baseline          0.8304   0.7181  ...   0.8119  0.7019
#          balanced_tuned    0.8548   0.7408  ...   0.8156  0.7306
# Voting   baseline          0.9134   0.7509  ...   0.8245  0.7401
#          balanced_tuned    0.9134   0.7509  ...   0.8245  0.7401

# [16 rows x 8 columns]

# [가치-국가명포함] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                        test_f1
# model  상태                     
# Voting baseline         0.7509
# RF     balanced_tuned   0.7489
#        baseline         0.7477
# ET     balanced_tuned   0.7445
#   Voting(baseline): 0.7518 ± 0.0068
#   RF(balanced_tuned): 0.7552 ± 0.0070
#   RF(baseline): 0.7514 ± 0.0094
#   ET(balanced_tuned): 0.7460 ± 0.0046

# [가치-국가명포함] 교차검증 요약
#                       mean     std
# RF(balanced_tuned)  0.7552  0.0079
# Voting(baseline)    0.7518  0.0076
# RF(baseline)        0.7514  0.0106
# ET(balanced_tuned)  0.7460  0.0051
# [가치-국가명제외] 피처 50개 (국가명 제외, 배제 원문항: ['OTT월지불금액_USD구간'])

# ##########################################################################
# #  [가치-국가명제외] 파이프라인 시작 — 피처 50개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.6206 / gap: 0.3783
# [DT-튜닝] best {'max_depth': 6, 'min_samples_leaf': 100, 'min_samples_split': 2} / test F1: 0.6201 / gap: 0.0251
# [RF-기본] test F1: 0.6901 / gap: 0.3088
# [RF-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'log2', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.6909 / gap: 0.3079
# [ET-기본] test F1: 0.6794 / gap: 0.3195
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 200} / test F1: 0.6651 / gap: 0.1856
# [AdaBoost-기본] test F1: 0.6120 / gap: 0.0176
# [AdaBoost-튜닝] best {'estimator__max_depth': 5, 'learning_rate': 0.05, 'n_estimators': 100} / test F1: 0.6274 / gap: 0.0336 / 실제 학습기 수 71/100
# [XGBoost-기본] test F1: 0.6699 / gap: 0.1648
# [XGBoost-튜닝] sample_weight 적용 채택 (test F1: 0.6692 / gap: 0.0933)
# [LightGBM-기본] test F1: 0.6519 / gap: 0.0810
# [LightGBM-튜닝] best {'class_weight': None, 'min_child_samples': 50, 'n_estimators': 300, 'num_leaves': 31} / test F1: 0.6559 / gap: 0.0951
# [CatBoost-기본] test F1: 0.6632 / gap: 0.1124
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
#  0.65215916 0.65763276 0.65250528 0.65605565 0.66102601 0.6636149
#  0.6654435  0.66877218 0.66956427 0.67246614 0.6742386  0.67593214]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.1} / test F1: 0.6825 / gap: 0.1978
# [Voting] RF: 'balanced_tuned' 채택 (test F1 0.6909)
# [Voting] LightGBM: 'balanced_tuned' 채택 (test F1 0.6559)
# [Voting] XGBoost: 'baseline' 채택 (test F1 0.6699)
# [Voting] CatBoost: 'balanced_tuned' 채택 (test F1 0.6825)
# [Voting] 단순평균 채택 (test F1: 0.6961)

# [가치-국가명제외] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9988   0.6206  ...   0.6206  0.6081
#          balanced_tuned    0.6452   0.6201  ...   0.6623  0.6065
# RF       baseline          0.9988   0.6901  ...   0.7650  0.6742
#          balanced_tuned    0.9988   0.6909  ...   0.7692  0.6741
# ET       baseline          0.9988   0.6794  ...   0.7566  0.6634
#          balanced_tuned    0.8506   0.6651  ...   0.7335  0.6532
# AdaBoost baseline          0.6296   0.6120  ...   0.6847  0.5878
#          balanced_tuned    0.6609   0.6274  ...   0.6896  0.6159
# XGBoost  baseline          0.8347   0.6699  ...   0.7316  0.6531
#          balanced_tuned    0.7625   0.6692  ...   0.7342  0.6582
# LightGBM baseline          0.7329   0.6519  ...   0.7296  0.6312
#          balanced_tuned    0.7510   0.6559  ...   0.7329  0.6359
# CatBoost baseline          0.7757   0.6632  ...   0.7384  0.6437
#          balanced_tuned    0.8803   0.6825  ...   0.7475  0.6715
# Voting   baseline          0.9238   0.6961  ...   0.7626  0.6810
#          balanced_tuned    0.9238   0.6961  ...   0.7626  0.6810

# [16 rows x 8 columns]

# [가치-국가명제외] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                          test_f1
# model    상태                     
# Voting   baseline         0.6961
# RF       balanced_tuned   0.6909
#          baseline         0.6901
# CatBoost balanced_tuned   0.6825
#   Voting(baseline): 0.6950 ± 0.0043
#   RF(balanced_tuned): 0.6921 ± 0.0043
#   RF(baseline): 0.6909 ± 0.0014
#   CatBoost(balanced_tuned): 0.6841 ± 0.0039

# [가치-국가명제외] 교차검증 요약
#                             mean     std
# Voting(baseline)          0.6950  0.0048
# RF(balanced_tuned)        0.6921  0.0048
# RF(baseline)              0.6909  0.0015
# CatBoost(balanced_tuned)  0.6841  0.0043
# [시청형태-국가명포함] 피처 58개 (국가명 포함, 배제 원문항: ['동반시청'])

# ##########################################################################
# #  [시청형태-국가명포함] 파이프라인 시작 — 피처 58개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.6563 / gap: 0.3430
# [DT-튜닝] best {'max_depth': 8, 'min_samples_leaf': 5, 'min_samples_split': 40} / test F1: 0.6757 / gap: 0.0308
# [RF-기본] test F1: 0.7177 / gap: 0.2816
# [RF-튜닝] best {'class_weight': None, 'max_depth': None, 'max_features': 'log2', 'min_samples_leaf': 1, 'n_estimators': 200} / test F1: 0.7118 / gap: 0.2875
# [ET-기본] test F1: 0.7108 / gap: 0.2885
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 400} / test F1: 0.6944 / gap: 0.1330
# [AdaBoost-기본] test F1: 0.6615 / gap: 0.0108
# [AdaBoost-튜닝] best {'estimator__max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 100} / test F1: 0.6822 / gap: 0.0107 / 실제 학습기 수 46/100
# [XGBoost-기본] test F1: 0.6958 / gap: 0.1681
# [XGBoost-튜닝] sample_weight 적용 채택 (test F1: 0.6996 / gap: 0.0910)
# [LightGBM-기본] test F1: 0.6942 / gap: 0.0705
# [LightGBM-튜닝] best {'class_weight': None, 'min_child_samples': 150, 'n_estimators': 300, 'num_leaves': 31} / test F1: 0.6938 / gap: 0.0704
# [CatBoost-기본] test F1: 0.6993 / gap: 0.1154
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
#  0.68785198 0.69301298 0.69009027 0.69386168 0.69315232 0.70047717
#  0.6963373  0.69965185 0.70040459 0.69851577 0.70209846 0.6970239 ]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.05} / test F1: 0.7069 / gap: 0.1202
# [Voting] RF: 'baseline' 채택 (test F1 0.7177)
# [Voting] LightGBM: 'baseline' 채택 (test F1 0.6942)
# [Voting] XGBoost: 'balanced_tuned' 채택 (test F1 0.6996)
# [Voting] CatBoost: 'balanced_tuned' 채택 (test F1 0.7069)
# [Voting] 단순평균 채택 (test F1: 0.7139)

# [시청형태-국가명포함] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9993   0.6563  ...   0.6563  0.6590
#          balanced_tuned    0.7065   0.6757  ...   0.7250  0.6773
# RF       baseline          0.9993   0.7177  ...   0.7977  0.7210
#          balanced_tuned    0.9993   0.7118  ...   0.8016  0.7153
# ET       baseline          0.9993   0.7108  ...   0.7904  0.7137
#          balanced_tuned    0.8275   0.6944  ...   0.7699  0.6966
# AdaBoost baseline          0.6722   0.6615  ...   0.7300  0.6675
#          balanced_tuned    0.6929   0.6822  ...   0.7483  0.6853
# XGBoost  baseline          0.8639   0.6958  ...   0.7590  0.6999
#          balanced_tuned    0.7906   0.6996  ...   0.7673  0.7025
# LightGBM baseline          0.7648   0.6942  ...   0.7643  0.6987
#          balanced_tuned    0.7642   0.6938  ...   0.7588  0.6980
# CatBoost baseline          0.8147   0.6993  ...   0.7737  0.7038
#          balanced_tuned    0.8270   0.7069  ...   0.7776  0.7097
# Voting   baseline          0.8916   0.7139  ...   0.7879  0.7172
#          balanced_tuned    0.8916   0.7139  ...   0.7879  0.7172

# [16 rows x 8 columns]

# [시청형태-국가명포함] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                        test_f1
# model  상태                     
# RF     baseline         0.7177
# Voting baseline         0.7139
# RF     balanced_tuned   0.7118
# ET     baseline         0.7108
#   RF(baseline): 0.7132 ± 0.0038
#   Voting(baseline): 0.7125 ± 0.0062
#   RF(balanced_tuned): 0.7164 ± 0.0032
#   ET(baseline): 0.7001 ± 0.0064

# [시청형태-국가명포함] 교차검증 요약
#                       mean     std
# RF(balanced_tuned)  0.7164  0.0036
# RF(baseline)        0.7132  0.0042
# Voting(baseline)    0.7125  0.0069
# ET(baseline)        0.7001  0.0072
# [시청형태-국가명제외] 피처 47개 (국가명 제외, 배제 원문항: ['동반시청'])

# ##########################################################################
# #  [시청형태-국가명제외] 파이프라인 시작 — 피처 47개, 표본 16627건
# ##########################################################################
# [DT-기본] test F1: 0.6451 / gap: 0.3542
# [DT-튜닝] best {'max_depth': 6, 'min_samples_leaf': 20, 'min_samples_split': 2} / test F1: 0.6608 / gap: 0.0231
# [RF-기본] test F1: 0.6959 / gap: 0.3033
# [RF-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'log2', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.7060 / gap: 0.2932
# [ET-기본] test F1: 0.6912 / gap: 0.3081
# [ET-튜닝] best {'class_weight': 'balanced_subsample', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 400} / test F1: 0.6946 / gap: 0.3047
# [AdaBoost-기본] test F1: 0.6519 / gap: 0.0088
# [AdaBoost-튜닝] best {'estimator__max_depth': 4, 'learning_rate': 0.05, 'n_estimators': 200} / test F1: 0.6631 / gap: 0.0176 / 실제 학습기 수 95/200
# [XGBoost-기본] test F1: 0.6755 / gap: 0.1642
# [XGBoost-튜닝] sample_weight 적용 채택 (test F1: 0.6887 / gap: 0.0931)
# [LightGBM-기본] test F1: 0.6752 / gap: 0.0827
# [LightGBM-튜닝] best {'class_weight': None, 'min_child_samples': 50, 'n_estimators': 300, 'num_leaves': 31} / test F1: 0.6812 / gap: 0.0939
# [CatBoost-기본] test F1: 0.6893 / gap: 0.1170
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
#  0.67820787 0.68473113 0.68093066 0.68655986 0.68595889 0.68842042
#  0.69133213 0.6895683  0.6918911  0.68787726 0.69298608 0.68784305]
#   warnings.warn(
# [CatBoost-튜닝] best {'auto_class_weights': 'Balanced', 'depth': 8, 'iterations': 300, 'learning_rate': 0.05} / test F1: 0.6957 / gap: 0.1222
# [Voting] RF: 'balanced_tuned' 채택 (test F1 0.7060)
# [Voting] LightGBM: 'balanced_tuned' 채택 (test F1 0.6812)
# [Voting] XGBoost: 'balanced_tuned' 채택 (test F1 0.6887)
# [Voting] CatBoost: 'balanced_tuned' 채택 (test F1 0.6957)
# [Voting] 가중평균 채택 (test F1: 0.7080)

# [시청형태-국가명제외] 종합 비교표
#                          train_f1  test_f1  ...  roc_auc  biz_f1
# model    상태                                 ...                 
# DT       baseline          0.9992   0.6451  ...   0.6452  0.6479
#          balanced_tuned    0.6838   0.6608  ...   0.7173  0.6653
# RF       baseline          0.9992   0.6959  ...   0.7860  0.7000
#          balanced_tuned    0.9992   0.7060  ...   0.7918  0.7102
# ET       baseline          0.9992   0.6912  ...   0.7756  0.6948
#          balanced_tuned    0.9992   0.6946  ...   0.7805  0.6984
# AdaBoost baseline          0.6607   0.6519  ...   0.7235  0.6583
#          balanced_tuned    0.6808   0.6631  ...   0.7326  0.6675
# XGBoost  baseline          0.8397   0.6755  ...   0.7468  0.6800
#          balanced_tuned    0.7818   0.6887  ...   0.7521  0.6918
# LightGBM baseline          0.7578   0.6752  ...   0.7520  0.6802
#          balanced_tuned    0.7751   0.6812  ...   0.7511  0.6862
# CatBoost baseline          0.8063   0.6893  ...   0.7596  0.6942
#          balanced_tuned    0.8179   0.6957  ...   0.7628  0.6989
# Voting   baseline          0.8925   0.7080  ...   0.7753  0.7116
#          balanced_tuned    0.8925   0.7080  ...   0.7753  0.7116

# [16 rows x 8 columns]

# [시청형태-국가명제외] cross_val_score(cv=5) 검증 대상(상위4, 중복제거):
#                          test_f1
# model    상태                     
# Voting   baseline         0.7080
# RF       balanced_tuned   0.7060
#          baseline         0.6959
# CatBoost balanced_tuned   0.6957
#   Voting(baseline): 0.7055 ± 0.0039
#   RF(balanced_tuned): 0.7023 ± 0.0065
#   RF(baseline): 0.7008 ± 0.0047
#   CatBoost(balanced_tuned): 0.6980 ± 0.0060

# [시청형태-국가명제외] 교차검증 요약
#                             mean     std
# Voting(baseline)          0.7055  0.0044
# RF(balanced_tuned)        0.7023  0.0073
# RF(baseline)              0.7008  0.0053
# CatBoost(balanced_tuned)  0.6980  0.0067

# ══════════════════════════════════════════════════════════════════════════
# PART F. 국가명 포함/제외 영향 비교 + 타겟별 최종 모델 선정(수동)
# ══════════════════════════════════════════════════════════════════════════

# ── F-1. 국가명 영향 비교 — [v14] 같은 모델끼리 짝지어 비교(페어비교) ──
#   Voting은 멤버 구성 자체가 변형(포함/제외)마다 달라질 수 있어 페어비교 대상에서 제외.
#   나머지 7개 모델 x 2상태(baseline/balanced_tuned) = 14쌍을 모델별로 국가명포함 vs
#   제외 test F1을 직접 비교 → "몇 %의 모델이 포함을 더 선호하는가(포함우세비율)"로
#   국가명 효과가 특정 모델의 우연이 아니라 여러 모델이 동의하는 진짜 효과인지 확인.
print('\n' + '#' * 74)
print('#  [PART F-1] 국가명 포함/제외 영향 — 모델고정 페어비교 (같은 모델끼리만 비교)')
print('#' * 74)

paired_rows = []
for target_name in TARGET_CONFIGS:
    summary_with = ALL_PIPELINES[(target_name, '국가명포함')]['summary_df']
    summary_without = ALL_PIPELINES[(target_name, '국가명제외')]['summary_df']
    common_idx = [idx for idx in summary_with.index if idx[0] != 'Voting' and idx in summary_without.index]
    for (model_name, state) in common_idx:
        f1_with = summary_with.loc[(model_name, state), 'test_f1']
        f1_without = summary_without.loc[(model_name, state), 'test_f1']
        paired_rows.append({'타겟': target_name, '모델': f'{model_name}({state})',
                             '국가명포함': f1_with, '국가명제외': f1_without, '차이(포함-제외)': f1_with - f1_without})
paired_df = pd.DataFrame(paired_rows)
print('\n[모델별 페어비교 상세]')
print(paired_df.round(4).to_string(index=False))

agreement_df = paired_df.groupby('타겟').agg(
    평균차이=('차이(포함-제외)', 'mean'),
    표준편차=('차이(포함-제외)', 'std'),
    포함우세비율=('차이(포함-제외)', lambda x: (x > 0).mean()),
    비교모델수=('차이(포함-제외)', 'size'),
).sort_values('평균차이', ascending=False)

print('\n[타겟별 요약 — 포함우세비율이 1.0에 가까울수록 "여러 모델이 동의하는 진짜 효과",')
print(' 0.5 근처면 "모델마다 갈리는 노이즈"에 가깝습니다]')
print(agreement_df.round(4))

# ##########################################################################
# #  [PART F-1] 국가명 포함/제외 영향 — 모델고정 페어비교 (같은 모델끼리만 비교)
# ##########################################################################

# [모델별 페어비교 상세]
#   타겟                       모델  국가명포함  국가명제외  차이(포함-제외)
#  참여도             DT(baseline) 0.7421 0.7386     0.0035
#  참여도       DT(balanced_tuned) 0.7734 0.7668     0.0067
#  참여도             RF(baseline) 0.7994 0.7932     0.0062
#  참여도       RF(balanced_tuned) 0.7994 0.7944     0.0051
#  참여도             ET(baseline) 0.7914 0.7755     0.0160
#  참여도       ET(balanced_tuned) 0.7874 0.7793     0.0080
#  참여도       AdaBoost(baseline) 0.7849 0.7649     0.0200
#  참여도 AdaBoost(balanced_tuned) 0.7803 0.7722     0.0081
#  참여도        XGBoost(baseline) 0.7989 0.7779     0.0210
#  참여도  XGBoost(balanced_tuned) 0.7951 0.7854     0.0097
#  참여도       LightGBM(baseline) 0.7872 0.7803     0.0069
#  참여도 LightGBM(balanced_tuned) 0.7855 0.7831     0.0024
#  참여도       CatBoost(baseline) 0.7964 0.7857     0.0107
#  참여도 CatBoost(balanced_tuned) 0.7984 0.7848     0.0136
# 이탈방어             DT(baseline) 0.6174 0.6088     0.0086
# 이탈방어       DT(balanced_tuned) 0.6327 0.6151     0.0176
# 이탈방어             RF(baseline) 0.7074 0.6711     0.0363
# 이탈방어       RF(balanced_tuned) 0.6999 0.6737     0.0262
# 이탈방어             ET(baseline) 0.6948 0.6574     0.0374
# 이탈방어       ET(balanced_tuned) 0.6886 0.6687     0.0199
# 이탈방어       AdaBoost(baseline) 0.6592 0.6196     0.0396
# 이탈방어 AdaBoost(balanced_tuned) 0.6600 0.6209     0.0391
# 이탈방어        XGBoost(baseline) 0.6837 0.6529     0.0308
# 이탈방어  XGBoost(balanced_tuned) 0.6784 0.6552     0.0232
# 이탈방어       LightGBM(baseline) 0.6697 0.6522     0.0175
# 이탈방어 LightGBM(balanced_tuned) 0.6730 0.6506     0.0224
# 이탈방어       CatBoost(baseline) 0.6862 0.6506     0.0356
# 이탈방어 CatBoost(balanced_tuned) 0.6899 0.6691     0.0208
#   가치             DT(baseline) 0.6876 0.6206     0.0671
#   가치       DT(balanced_tuned) 0.6833 0.6201     0.0631
#   가치             RF(baseline) 0.7477 0.6901     0.0576
#   가치       RF(balanced_tuned) 0.7489 0.6909     0.0579
#   가치             ET(baseline) 0.7379 0.6794     0.0585
#   가치       ET(balanced_tuned) 0.7445 0.6651     0.0794
#   가치       AdaBoost(baseline) 0.6456 0.6120     0.0336
#   가치 AdaBoost(balanced_tuned) 0.6917 0.6274     0.0643
#   가치        XGBoost(baseline) 0.7257 0.6699     0.0557
#   가치  XGBoost(balanced_tuned) 0.7270 0.6692     0.0578
#   가치       LightGBM(baseline) 0.7130 0.6519     0.0611
#   가치 LightGBM(balanced_tuned) 0.7277 0.6559     0.0718
#   가치       CatBoost(baseline) 0.7181 0.6632     0.0549
#   가치 CatBoost(balanced_tuned) 0.7408 0.6825     0.0583
# 시청형태             DT(baseline) 0.6563 0.6451     0.0112
# 시청형태       DT(balanced_tuned) 0.6757 0.6608     0.0150
# 시청형태             RF(baseline) 0.7177 0.6959     0.0218
# 시청형태       RF(balanced_tuned) 0.7118 0.7060     0.0058
# 시청형태             ET(baseline) 0.7108 0.6912     0.0197
# 시청형태       ET(balanced_tuned) 0.6944 0.6946    -0.0001
# 시청형태       AdaBoost(baseline) 0.6615 0.6519     0.0096
# 시청형태 AdaBoost(balanced_tuned) 0.6822 0.6631     0.0191
# 시청형태        XGBoost(baseline) 0.6958 0.6755     0.0203
# 시청형태  XGBoost(balanced_tuned) 0.6996 0.6887     0.0109
# 시청형태       LightGBM(baseline) 0.6942 0.6752     0.0191
# 시청형태 LightGBM(balanced_tuned) 0.6938 0.6812     0.0126
# 시청형태       CatBoost(baseline) 0.6993 0.6893     0.0100
# 시청형태 CatBoost(balanced_tuned) 0.7069 0.6957     0.0112

# [타겟별 요약 — 포함우세비율이 1.0에 가까울수록 "여러 모델이 동의하는 진짜 효과",
#  0.5 근처면 "모델마다 갈리는 노이즈"에 가깝습니다]
#         평균차이    표준편차  포함우세비율  비교모델수
# 타겟                                 
# 가치    0.0601  0.0102  1.0000     14
# 이탈방어  0.0268  0.0097  1.0000     14
# 시청형태  0.0133  0.0063  0.9286     14
# 참여도   0.0098  0.0058  1.0000     14

# ── F-2. 2단계 최종 선정: (1) 페어비교로 국가명 포함여부 결정 → (2) 그 안에서 베스트모델 선정 ──
FINAL_MODEL_CHOICE = {}
for target_name in TARGET_CONFIGS:
    agree_row = agreement_df.loc[target_name]
    chosen_variant = '국가명포함' if agree_row['포함우세비율'] > 0.5 else '국가명제외'
    cv_summary = ALL_PIPELINES[(target_name, chosen_variant)]['cv_summary']
    best_model_label = cv_summary.index[0]
    model_name, state = best_model_label.replace(')', '').split('(')
    FINAL_MODEL_CHOICE[target_name] = (chosen_variant, model_name, state)
    print(f"[자동추천] {target_name}: 포함우세비율={agree_row['포함우세비율']:.2f}(평균차이 "
          f"{agree_row['평균차이']:+.4f}) → 1단계에서 '{chosen_variant}' 채택 "
          f"→ 2단계로 그 안의 최고모델 {model_name}({state}) 선정 (cv평균 {cv_summary.iloc[0]['mean']:.4f})")

# 필요하면 아래처럼 특정 타겟만 수동으로 덮어쓰세요, 예:
# FINAL_MODEL_CHOICE['가치'] = ('국가명포함', 'RF', 'balanced_tuned')

# [수동 확정] gap 작고 성능 준수한 AdaBoost(balanced_tuned)로 4개 타겟 전부 통일
FINAL_MODEL_CHOICE['참여도'] = ('국가명제외', 'AdaBoost', 'balanced_tuned')
FINAL_MODEL_CHOICE['이탈방어'] = ('국가명포함', 'AdaBoost', 'balanced_tuned')
FINAL_MODEL_CHOICE['가치'] = ('국가명포함', 'AdaBoost', 'balanced_tuned')
FINAL_MODEL_CHOICE['시청형태'] = ('국가명제외', 'AdaBoost', 'balanced_tuned')

final_models = {}
for target_name, (variant_name, model_name, state) in FINAL_MODEL_CHOICE.items():
    pipe = ALL_PIPELINES[(target_name, variant_name)]
    if model_name not in pipe['results']:
        raise ValueError(f"[{target_name}] '{model_name}'은 결과에 없습니다: {list(pipe['results'].keys())}")
    model, metrics = pipe['results'][model_name][state]
    final_models[target_name] = (variant_name, model, metrics)

    print(f"\n===== [{target_name}] 최종 선정: {variant_name} / {model_name}({state}) =====")
    print(f"test F1: {metrics['f1_test']:.4f} / gap: {metrics['gap']:.4f} / "
          f"kappa: {metrics['kappa']:.4f} / mcc: {metrics['mcc']:.4f} / roc_auc: {metrics['roc_auc']:.4f}")
    print(classification_report(pipe['test_y'], metrics['pred_test'], target_names=pipe['label_names']))

# ── 4개 타겟 최종모델 confusion matrix ────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
for ax, target_name in zip(axes, TARGET_CONFIGS):
    variant_name, model, metrics = final_models[target_name]
    pipe = ALL_PIPELINES[(target_name, variant_name)]
    cm = confusion_matrix(pipe['test_y'], metrics['pred_test'])
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipe['label_names']).plot(
        ax=ax, cmap='Blues', values_format='d', colorbar=False)
    ax.set_title(f"{target_name} ({variant_name})\n{FINAL_MODEL_CHOICE[target_name][1]}({FINAL_MODEL_CHOICE[target_name][2]})",
                 fontsize=10)
plt.tight_layout()
plt.savefig('v14_confusion_matrix_4targets.png', dpi=120)
plt.show()

# ── 변수중요도 ────────────────────────────────────────────────────────────
for target_name in TARGET_CONFIGS:
    variant_name, model, metrics = final_models[target_name]
    if not hasattr(model, 'feature_importances_'):
        continue
    pipe = ALL_PIPELINES[(target_name, variant_name)]
    feat_cols = pipe['train_x'].columns.tolist()
    raw_importance = pd.Series(model.feature_importances_, index=feat_cols)

    def to_original_var(col):
        for base in ORDINAL_MAPS_FULL:
            if col == base:
                return col
        for nc in NOMINAL_COLS_FULL:
            if col.startswith(nc + '_'):
                return nc
        return col

    grouped = raw_importance.groupby(to_original_var).sum().sort_values(ascending=False)
    print(f'\n===== [{target_name} ({variant_name})] 변수중요도(원 변수 단위) =====')
    print(grouped)

# ══════════════════════════════════════════════════════════════════════════
# PART G. 타겟별(최종 선정 4개) 테스트셋 예측결과 저장
# ══════════════════════════════════════════════════════════════════════════

for target_name in TARGET_CONFIGS:
    variant_name, model, metrics = final_models[target_name]
    pipe = ALL_PIPELINES[(target_name, variant_name)]
    pred = metrics['pred_test']
    actual = pipe['test_y'].reset_index(drop=True)

    df_result = pd.DataFrame({'actual': actual, 'predicted': pred})
    df_result['일치여부'] = df_result['actual'] == df_result['predicted']
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(pipe['test_x'])
        for i in range(proba.shape[1]):
            df_result[f'class{i}_prob'] = proba[:, i]

    fname = f'v14_test_predictions_{target_name}_{variant_name}.csv'
    df_result.to_csv(fname, index=False, encoding='utf-8-sig')
    print(f"[{target_name}({variant_name})] 정확도 {df_result['일치여부'].mean()*100:.1f}% / 저장: {fname}")

paired_df.to_csv('v14_country_impact_paired_detail.csv', index=False, encoding='utf-8-sig')
agreement_df.to_csv('v14_country_impact_agreement.csv', encoding='utf-8-sig')
print('\n[저장 완료] v14_country_impact_paired_detail.csv (모델별 상세), '
      'v14_country_impact_agreement.csv (타겟별 요약)')
print('\n========== v14 파이프라인 종료 (4타겟 x 국가명포함/제외 8종, 모델고정 페어비교) ==========')

# [자동추천] 참여도: 포함우세비율=1.00(평균차이 +0.0098) → 1단계에서 '국가명포함' 채택 → 2단계로 그 안의 최고모델 Voting(baseline) 선정 (cv평균 0.8033)
# [자동추천] 이탈방어: 포함우세비율=1.00(평균차이 +0.0268) → 1단계에서 '국가명포함' 채택 → 2단계로 그 안의 최고모델 RF(balanced_tuned) 선정 (cv평균 0.6941)
# [자동추천] 가치: 포함우세비율=1.00(평균차이 +0.0601) → 1단계에서 '국가명포함' 채택 → 2단계로 그 안의 최고모델 RF(balanced_tuned) 선정 (cv평균 0.7552)
# [자동추천] 시청형태: 포함우세비율=0.93(평균차이 +0.0133) → 1단계에서 '국가명포함' 채택 → 2단계로 그 안의 최고모델 RF(balanced_tuned) 선정 (cv평균 0.7164)

# ===== [참여도] 최종 선정: 국가명제외 / AdaBoost(balanced_tuned) =====
# test F1: 0.7722 / gap: -0.0009 / kappa: 0.5468 / mcc: 0.5529 / roc_auc: 0.8601
#               precision    recall  f1-score   support

#       0(저이용)       0.67      0.80      0.73      1231
#       1(고이용)       0.87      0.77      0.81      2095

#     accuracy                           0.78      3326
#    macro avg       0.77      0.78      0.77      3326
# weighted avg       0.79      0.78      0.78      3326


# ===== [이탈방어] 최종 선정: 국가명포함 / AdaBoost(balanced_tuned) =====
# test F1: 0.6600 / gap: 0.0024 / kappa: 0.3211 / mcc: 0.3222 / roc_auc: 0.7175
#               precision    recall  f1-score   support

#    0(해지경험없음)       0.62      0.68      0.65      1549
#    1(해지경험있음)       0.70      0.64      0.67      1777

#     accuracy                           0.66      3326
#    macro avg       0.66      0.66      0.66      3326
# weighted avg       0.66      0.66      0.66      3326


# ===== [가치] 최종 선정: 국가명포함 / AdaBoost(balanced_tuned) =====
# test F1: 0.6917 / gap: 0.0244 / kappa: 0.3848 / mcc: 0.3866 / roc_auc: 0.7736
#               precision    recall  f1-score   support

#       0(저결제)       0.66      0.59      0.62      1375
#       1(고결제)       0.73      0.79      0.76      1951

#     accuracy                           0.71      3326
#    macro avg       0.70      0.69      0.69      3326
# weighted avg       0.70      0.71      0.70      3326


# ===== [시청형태] 최종 선정: 국가명제외 / AdaBoost(balanced_tuned) =====
# test F1: 0.6631 / gap: 0.0176 / kappa: 0.3276 / mcc: 0.3289 / roc_auc: 0.7326
#               precision    recall  f1-score   support

#      0(단독시청)       0.65      0.59      0.62      1523
#      1(공동시청)       0.68      0.73      0.71      1803

#     accuracy                           0.67      3326
#    macro avg       0.67      0.66      0.66      3326
# weighted avg       0.67      0.67      0.67      3326


# ===== [참여도 (국가명제외)] 변수중요도(원 변수 단위) =====
# 하루평균이용시간(주말)      0.758741
# OTT월지불금액_USD구간    0.070709
# 이용장소(주중)          0.030961
# 가구원수              0.029185
# 직업                0.023728
# 이용장소(주말)          0.020708
# OTT이용빈도           0.018956
# 동반시청              0.009802
# OTT개수에대한생각        0.007846
# 연령                0.007120
# 주이용기기(OTT한정)      0.007108
# 해지경험유무            0.005224
# 가구월평균소득_USD구간     0.004142
# 신규OTT등장시행동        0.003854
# 성별                0.001038
# 자녀동거여부            0.000876
# dtype: float64

# ===== [이탈방어 (국가명포함)] 변수중요도(원 변수 단위) =====
# 국가명               0.362607
# 신규OTT등장시행동        0.159468
# 이용장소(주말)          0.096306
# OTT개수에대한생각        0.072576
# 연령                0.064443
# 하루평균이용시간(주말)      0.044613
# 직업                0.036776
# OTT월지불금액_USD구간    0.031541
# 가구월평균소득_USD구간     0.028075
# 주이용기기(OTT한정)      0.023269
# 동반시청              0.018796
# 이용장소(주중)          0.017895
# 하루평균이용시간(주중)      0.015171
# OTT이용빈도           0.010375
# 자녀동거여부            0.006825
# 가구원수              0.006559
# 성별                0.004707
# dtype: float64

# ===== [가치 (국가명포함)] 변수중요도(원 변수 단위) =====
# 국가명              0.875530
# OTT이용빈도          0.024535
# 가구월평균소득_USD구간    0.016512
# 자녀동거여부           0.016192
# 직업               0.013526
# 하루평균이용시간(주말)     0.011984
# 연령               0.009445
# 신규OTT등장시행동       0.009369
# OTT개수에대한생각       0.006319
# 하루평균이용시간(주중)     0.004214
# 동반시청             0.003440
# 이용장소(주중)         0.002277
# 해지경험유무           0.002059
# 이용장소(주말)         0.001782
# 주이용기기(OTT한정)     0.001769
# 가구원수             0.001047
# 성별               0.000000
# dtype: float64

# ===== [시청형태 (국가명제외)] 변수중요도(원 변수 단위) =====
# 가구원수              0.566263
# 주이용기기(OTT한정)      0.128476
# 자녀동거여부            0.101210
# 이용장소(주말)          0.033477
# 하루평균이용시간(주말)      0.032378
# 연령                0.032251
# 직업                0.027942
# OTT이용빈도           0.023724
# 가구월평균소득_USD구간     0.013999
# OTT월지불금액_USD구간    0.013462
# 신규OTT등장시행동        0.010617
# 하루평균이용시간(주중)      0.007448
# 성별                0.004245
# 이용장소(주중)          0.002370
# OTT개수에대한생각        0.001425
# 해지경험유무            0.000711
# dtype: float64
# [참여도(국가명제외)] 정확도 78.0% / 저장: v14_test_predictions_참여도_국가명제외.csv
# [이탈방어(국가명포함)] 정확도 66.0% / 저장: v14_test_predictions_이탈방어_국가명포함.csv
# [가치(국가명포함)] 정확도 70.7% / 저장: v14_test_predictions_가치_국가명포함.csv
# [시청형태(국가명제외)] 정확도 66.9% / 저장: v14_test_predictions_시청형태_국가명제외.csv

# [저장 완료] v14_country_impact_paired_detail.csv (모델별 상세), v14_country_impact_agreement.csv (타겟별 요약)

# ========== v14 파이프라인 종료 (4타겟 x 국가명포함/제외 8종, 모델고정 페어비교) ==========
