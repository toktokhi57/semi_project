# -*- coding: utf-8 -*-
"""
Created on Tue Jun 23 15:02:21 2026
"""

import pandas as pd
df = pd.read_csv('ott_clean_filtered.csv', encoding = 'cp949')

# ── 1. 가구원수: (연령, 자녀동거여부) 그룹별 최빈값으로 대치 ──────────────────
def mode_fill(series):
    m = series.mode()
    return m.iloc[0] if not m.empty else series

df['가구원수'] = df.groupby(['연령', '자녀동거여부'])['가구원수'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
)

# 그룹 내 값이 전부 null인 경우 → 전체 최빈값으로 보완
if df['가구원수'].isnull().any():
    df['가구원수'] = df['가구원수'].fillna(df['가구원수'].mode().iloc[0])

# ── 2. 가구월평균소득_USD구간: 직업별 그룹 최빈값으로 대치 ────────────────────
df['가구월평균소득_USD구간'] = df.groupby('직업')['가구월평균소득_USD구간'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
)

# 그룹 내 값이 전부 null인 경우 → 전체 최빈값으로 보완
if df['가구월평균소득_USD구간'].isnull().any():
    df['가구월평균소득_USD구간'] = df['가구월평균소득_USD구간'].fillna(df['가구월평균소득_USD구간'].mode().iloc[0])

# ── 3. 확인 ──────────────────────────────────────────────────────────────────
print('가구원수 결측치:', df['가구원수'].isnull().sum())
print('가구월평균소득_USD구간 결측치:', df['가구월평균소득_USD구간'].isnull().sum())


# 데이터 분리 

X = df.drop(columns = ['해지경험유무', 'id', '조사연도'])
y = df['해지경험유무']

y = y.map({'예':1, '아니오':0}).astype('int')

X['OTT개수에대한생각'] = X['OTT개수에대한생각'].map({'매우많다' : 1, '매우적다' : 1, '많다' : 2, '적다':2, '적당하다':3}).astype('object')

X.columns
nominal_cols = ['성별', '국가명', '직업', '주이용기기(OTT한정)', '자녀동거여부', '이용장소(주중)', '이용장소(주말)', '주이용기기(OTT한정)', '동반시청']

X_onehot = pd.get_dummies(
    X,
    columns=nominal_cols,
    drop_first=True
)

X['OTT개수에대한생각'] = X['OTT개수에대한생각'].map({'매우많다' : 1, '매우적다' : 1, '많다' : 2, '적다':2, '적당하다':3})
X_onehot['연령'] = X_onehot['연령'].map({'15-19':0, '20-24':1, '25-29':2, '30-34':3, '35-39':4, '40-44':5, '45-49':6, '50-54':7})
X_onehot['가구원수'] = X_onehot['가구원수'].map({'1명':0, '2명':1, '3명':2, '4명':3, '5명 이상':4})
X_onehot['가구월평균소득_USD구간'] = X_onehot['가구월평균소득_USD구간'].map({'USD 3,000미만' : 0, 'USD 3,000-4,999' : 1, 'USD 5,000-7,999' : 2, 
                                                           'USD 8,000-11,999' : 3, 'USD 12,000-19,999' : 4, 'USD 20,000이상' : 5})
X.columns
X_onehot['OTT월지불금액_USD구간'] = X_onehot['OTT월지불금액_USD구간'].map({'USD 5미만':0, 'USD 5-9':1, 'USD 10-14':2, 'USD 15-19':3,
                                                             'USD 20-29':4, 'USD 30이상' : 5})

from sklearn.model_selection import train_test_split
train_x, test_x, train_y, test_y = train_test_split(X, y, random_state=0)   
















