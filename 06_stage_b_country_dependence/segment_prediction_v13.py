# -*- coding: utf-8 -*-
"""
OTT 고객 예측 v13 — 4개 단일축 타겟 x 국가명 포함/제외 8종 전면 비교

v12까지는 타겟마다 국가명 포함/제외 중 하나만 사전에 정해서(단발성 RF 테스트 기준으로)
고정해서 돌렸음. v12 실측(8모델+Voting+cv=5 교차검증까지 거친 결과, cv평균 기준) 요약:
  - 참여도(이용시간, 국가명 제외): RF(balanced_tuned) cv 0.7916 ± 0.0061
  - 이탈방어(해지경험, 국가명 포함): RF(balanced_tuned) cv 0.6941 ± 0.0043
  - 가치(결제금액, 국가명 포함):     RF(balanced_tuned) cv 0.7552 ± 0.0079
  - 시청형태(동반시청, 국가명 제외): Voting(baseline)   cv 0.7055 ± 0.0044
네 타겟 다 0.69~0.79로 준수하지만, "국가명을 넣었을 때/뺐을 때 실제로 얼마나 차이나는가"는
본격 파이프라인 급으로 검증된 적이 없었음(단발성 RF 1회 테스트가 근거의 전부였음).

v13 변경 사항
  [수정] 4개 타겟 x 2(국가명 포함/제외) = 8개 조합을 전부 본격 파이프라인(8모델+Voting+
    cv=5 교차검증)으로 돌려서 "국가명 영향"을 정식으로 검증. PART F-1에서 타겟별 비교표를
    자동 산출(국가명포함 최고cv평균 - 국가명제외 최고cv평균).
  [자동선정] 타겟별로 국가명포함/제외 중 cv평균이 더 높은 쪽 + 그 안의 1위 모델을 자동
    추천하되, FINAL_MODEL_CHOICE를 수동으로 덮어쓸 수 있게 남겨둠.
  ※ 파이프라인이 8번(4타겟x2변형) 도므로 v12(4번) 대비 실행시간이 약 2배로 늘어남.

v13 구조 (참고 — v12와 동일한 4개 타겟)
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
#   [v13 변경] 이전엔 타겟마다 국가명 포함/제외 중 하나만 고정해서 썼는데, 이번엔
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

# ══════════════════════════════════════════════════════════════════════════
# PART F. 국가명 포함/제외 영향 비교 + 타겟별 최종 모델 선정(수동)
# ══════════════════════════════════════════════════════════════════════════

# ── F-1. 국가명 영향 비교표 — 각 (타겟,변형)의 교차검증 1위 모델을 기준으로 비교 ──
print('\n' + '#' * 74)
print('#  [PART F-1] 국가명 포함/제외 영향 비교 (교차검증 cv=5 기준 1위 모델)')
print('#' * 74)

compare_rows = []
for target_name in TARGET_CONFIGS:
    row = {'타겟': target_name}
    for variant_name in COUNTRY_VARIANTS:
        cv_summary = ALL_PIPELINES[(target_name, variant_name)]['cv_summary']
        best_model_label = cv_summary.index[0]
        best_mean = cv_summary.iloc[0]['mean']
        row[f'{variant_name}_최고cv평균'] = best_mean
        row[f'{variant_name}_최고모델'] = best_model_label
    row['국가명영향(포함-제외)'] = row['국가명포함_최고cv평균'] - row['국가명제외_최고cv평균']
    compare_rows.append(row)

compare_df = pd.DataFrame(compare_rows).set_index('타겟').sort_values('국가명영향(포함-제외)', ascending=False)
print(compare_df.round(4))
print('\n※ 국가명영향이 클수록(양수) "국가별 차등 전략"에, 0에 가까울수록 "국가 무관 보편 전략"에 힘이 실립니다.')



# ── F-2. 타겟별 최종 모델 선정(수동) ────────────────────────────────────
# <- 위 비교표와 각 (타겟,변형)의 cv_summary를 보고 (국가명변형, 모델명, 상태)를 직접 지정하세요.
#    기본값은 타겟별로 국가명포함/제외 중 교차검증 평균이 더 높았던 쪽 + 그 안의 1위 모델입니다.
FINAL_MODEL_CHOICE = {}
for target_name in TARGET_CONFIGS:
    variants_cv = {vn: ALL_PIPELINES[(target_name, vn)]['cv_summary'].iloc[0]['mean'] for vn in COUNTRY_VARIANTS}
    best_variant = max(variants_cv, key=variants_cv.get)
    best_model_label = ALL_PIPELINES[(target_name, best_variant)]['cv_summary'].index[0]
    model_name, state = best_model_label.replace(')', '').split('(')
    FINAL_MODEL_CHOICE[target_name] = (best_variant, model_name, state)
    print(f"[자동추천] {target_name}: {best_variant} / {model_name}({state}) "
          f"(cv평균 {variants_cv[best_variant]:.4f})")

# 필요하면 아래처럼 특정 타겟만 수동으로 덮어쓰세요, 예:
# FINAL_MODEL_CHOICE['가치'] = ('국가명포함', 'RF', 'balanced_tuned')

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
plt.savefig('v13_confusion_matrix_4targets.png', dpi=120)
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

    fname = f'v13_test_predictions_{target_name}_{variant_name}.csv'
    df_result.to_csv(fname, index=False, encoding='utf-8-sig')
    print(f"[{target_name}({variant_name})] 정확도 {df_result['일치여부'].mean()*100:.1f}% / 저장: {fname}")

compare_df.to_csv('v13_country_impact_comparison.csv', encoding='utf-8-sig')
print('\n[저장 완료] v13_country_impact_comparison.csv (국가명 영향 비교표)')
print('\n========== v13 파이프라인 종료 (4타겟 x 국가명포함/제외 8종 비교) ==========')
