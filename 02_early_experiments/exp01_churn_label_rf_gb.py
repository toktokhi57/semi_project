# -*- coding: utf-8 -*-
"""
Created on Mon Jun 22 10:18:01 2026
"""
import pandas as pd
df = pd.read_csv('ott_clean_filtered.csv', encoding = 'cp949')

X = df.drop(columns = ['해지경험유무', 'id', '조사연도'])
y = df['해지경험유무']

X['가구원수'].unique()
X['OTT개수에대한생각'].unique()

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

y = y.map({'예':1, '아니오':0}).astype('int')

X['OTT개수에대한생각'] = X['OTT개수에대한생각'].map({'매우많다' : 1, '매우적다' : 1, '많다' : 2, '적다':2, '적당하다':3}).astype('object')
from sklearn.preprocessing import LabelEncoder

obj_cols = X.select_dtypes('object').columns

for cname in obj_cols :
    enc = LabelEncoder()
    X[cname] = enc.fit_transform(X[cname])
    
from sklearn.model_selection import train_test_split
train_x, test_x, train_y, test_y = train_test_split(X, y, random_state=0)    

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier

m_rf = RandomForestClassifier(random_state=0)
m_rf.fit(train_x, train_y)
m_rf.score(train_x, train_y)       # 0.9995
m_rf.score(test_x, test_y)         # 0.6836

from sklearn.metrics import classification_report

pred = m_rf.predict(test_x)

print(classification_report(test_y, pred))

m_gb = GradientBoostingClassifier(random_state=0)
m_gb.fit(train_x, train_y)
m_gb.score(train_x, train_y)   # 0.6731
m_gb.score(test_x, test_y)     # 0.6667

pred = m_gb.predict(test_x)

print(classification_report(test_y, pred))

from sklearn.model_selection import GridSearchCV

# 1. RandomForest GridSearch
rf = RandomForestClassifier(random_state=0)

rf_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 3, 5],
    'max_features': ['sqrt', 'log2']
}

grid_rf = GridSearchCV(
    rf,
    param_grid=rf_params,
    cv=5,
    scoring='f1',      # 해지=1 기준 F1
    n_jobs=1
)

grid_rf.fit(train_x, train_y)

print("RF best params:", grid_rf.best_params_)
print("RF best CV score:", grid_rf.best_score_)

best_rf = grid_rf.best_estimator_
pred_rf = best_rf.predict(test_x)

print(classification_report(test_y, pred_rf))

# 2. GradientBoosting GridSearch
gb = GradientBoostingClassifier(random_state=0)

gb_params = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [2, 3, 4],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 3, 5]
}

grid_gb = GridSearchCV(
    gb,
    param_grid=gb_params,
    cv=5,
    scoring='f1',      # 해지=1 기준 F1
    n_jobs=-1
)

grid_gb.fit(train_x, train_y)

print("GB best params:", grid_gb.best_params_) 
# GB best params: {'learning_rate': 0.01, 'max_depth': 2, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
print("GB best CV score:", grid_gb.best_score_) 
# GB best CV score: 0.704056741068934

best_gb = grid_gb.best_estimator_
pred_gb = best_gb.predict(test_x)

print(classification_report(test_y, pred_gb))


# 변수 중요도
imp = pd.DataFrame({
    '변수명': train_x.columns,
    '중요도': best_rf.feature_importances_
})

imp = imp.sort_values('중요도', ascending=False)

print(imp.head(20))
