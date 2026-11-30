# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 00:34:22 2026
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix, cohen_kappa_score
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

# 1. 데이터 로드 및 전처리
df = pd.read_csv('ott_clean_filtered.csv', encoding='cp949')

# 결측치 처리 (원본 동일)
df['가구원수'] = df.groupby(['연령', '자녀동거여부'])['가구원수'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
)
df['가구월평균소득_USD구간'] = df.groupby('직업')['가구월평균소득_USD구간'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
)

# '모르겠다' 분리
df_clean = df[df['신규OTT등장시행동'] != '모르겠다'].copy().reset_index(drop=True)
df_dontknow = df[df['신규OTT등장시행동'] == '모르겠다'].copy().reset_index(drop=True)

# 2. 3대 타겟 행동 변수 파생 및 4대 매트릭스 라벨(Y) 도출
df_clean['전환의향_이진'] = df_clean['신규OTT등장시행동'].apply(lambda x: 1 if x in ['추가구독', '교체구독'] else 0)
df_clean['해지경험_이진'] = df_clean['해지경험유무'].apply(lambda x: 1 if x == '예' else 0)

fatigue_map = {'매우적다': 1, '적다': 1, '적당하다': 2, '많다': 3, '매우많다': 3}
df_clean['구독피로도_3구간'] = df_clean['OTT개수에대한생각'].map(fatigue_map).fillna(2).astype(int)

def assign_segment(row):
    if row['전환의향_이진'] == 0:
        return 3  # Seg 3: 이탈 방어/이동 유저
    elif row['전환의향_이진'] == 1 and row['해지경험_이진'] == 0:
        return 0  # Seg 0: 고충성 락인 유저
    elif row['전환의향_이진'] == 1 and row['해지경험_이진'] == 1 and row['구독피로도_3구간'] == 3:
        return 2  # Seg 2: 스위칭 헤비 유저
    else:
        return 1  # Seg 1: 활성 교체/탐색 유저

df_clean['Segment'] = df_clean.apply(assign_segment, axis=1)

print("=== 4대 세그먼트 매트릭스 도출 결과 (Entropy = 1.0) ===")
print((df_clean['Segment'].value_counts(normalize=True).sort_index() * 100).round(1))

# 3. ML 분류 예측 (독립변수 X: 인구통계 + 시청행태 변수)
EXCLUDE_COLS = ['Segment', 'id', '조사연도', '신규OTT등장시행동', '해지경험유무', 'OTT개수에대한생각', '전환의향_이진', '해지경험_이진', '구독피로도_3구간']
FEATURE_COLS = [c for c in df_clean.columns if c not in EXCLUDE_COLS]

X = pd.get_dummies(df_clean[FEATURE_COLS], drop_first=True)
y = df_clean['Segment'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# ML 학습 (CatBoost)
model = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, random_state=42, verbose=0)
model.fit(X_train, y_train)

pred_tr = model.predict(X_train)
pred_te = model.predict(X_test)

print(f"\n[분류 성능] Train Macro F1: {f1_score(y_train, pred_tr, average='macro'):.4f}")
print(f"[분류 성능] Test Macro F1 : {f1_score(y_test, pred_te, average='macro'):.4f}")
print(f"Cohen's Kappa : {cohen_kappa_score(y_test, pred_te):.4f}")

# 4. '모르겠다' 1,882명 예측
X_dk = pd.get_dummies(df_dontknow[FEATURE_COLS], drop_first=True).reindex(columns=X.columns, fill_value=0)
pred_dk = model.predict(X_dk).ravel()

df_dontknow['predicted_segment'] = pred_dk
print("\n=== '모르겠다' (1,882명) 세그먼트 예측 비중 (%) ===")
print((pd.Series(pred_dk).value_counts(normalize=True).sort_index() * 100).round(1))