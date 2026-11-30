# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 09:53:20 2026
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

df['신규OTT등장시행동'].value_counts()

df1 = df[df['신규OTT등장시행동'] == '모르겠다']
df2 = df[df['신규OTT등장시행동'] != '모르겠다']

df1.info()
df2.info()

X = df2.drop(columns = ['신규OTT등장시행동', 'id', '조사연도'])
y = df2['신규OTT등장시행동']
y.unique()

y = y.map({'구독안함':0, '추가구독':1, '교체구독':2}).astype('int')
y = y.map({'구독안함':0, '추가구독':1, '교체구독':1}).astype('int')


X['OTT개수에대한생각'] = X['OTT개수에대한생각'].map({'매우많다' : 1, '매우적다' : 1, '많다' : 2, '적다':2, '적당하다':3}).astype('object')
from sklearn.preprocessing import LabelEncoder

obj_cols = X.select_dtypes('object').columns

for cname in obj_cols :
    enc = LabelEncoder()
    X[cname] = enc.fit_transform(X[cname])
    
from sklearn.model_selection import train_test_split
train_x, test_x, train_y, test_y = train_test_split(X, y, random_state=0)    

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

m_rf = RandomForestClassifier(random_state=0)
m_rf.fit(train_x, train_y)
m_rf.score(train_x, train_y)       # 0.9996018157203154
m_rf.score(test_x, test_y)         # 0.6851409460105112

from sklearn.metrics import classification_report

pred = m_rf.predict(test_x)

print(classification_report(test_y, pred))

#               precision    recall  f1-score   support

#            0       0.68      0.62      0.65      1966
#            1       0.69      0.75      0.72      2220

#     accuracy                           0.69      4186
#    macro avg       0.68      0.68      0.68      4186
# weighted avg       0.68      0.69      0.68      4186

m_gb = GradientBoostingClassifier(random_state=0)
m_gb.fit(train_x, train_y)
m_gb.score(train_x, train_y)   # 0.6757983594807677
m_gb.score(test_x, test_y)     # 0.659818442427138

pred = m_gb.predict(test_x)

print(classification_report(test_y, pred))

#               precision    recall  f1-score   support

#            0       0.66      0.58      0.62      1966
#            1       0.66      0.73      0.69      2220

#     accuracy                           0.66      4186
#    macro avg       0.66      0.66      0.66      4186
# weighted avg       0.66      0.66      0.66      4186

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
# RF best params: {'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 3, 'min_samples_split': 2, 'n_estimators': 200}
print("RF best CV score:", grid_rf.best_score_)
# RF best CV score: 0.721311860927585

best_rf = grid_rf.best_estimator_
pred_rf = best_rf.predict(test_x)

print(classification_report(test_y, pred_rf))

#               precision    recall  f1-score   support

#            0       0.70      0.61      0.65      1966
#            1       0.69      0.77      0.73      2220

#     accuracy                           0.69      4186
#    macro avg       0.70      0.69      0.69      4186
# weighted avg       0.70      0.69      0.69      4186

from sklearn.ensemble import RandomForestClassifier

best_params_rf = {
    'max_depth': None,
    'max_features': 'sqrt',
    'min_samples_leaf': 3,
    'min_samples_split': 2,
    'n_estimators': 200
}

rf = RandomForestClassifier(**best_params_rf, random_state=0)
rf.fit(train_x, train_y)

print("RF best CV score:", grid_rf.best_score_)
print("RF Train score:", rf.score(train_x, train_y))
print("RF Test score:",  rf.score(test_x, test_y))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

best_params_rf = {
    'max_depth': None,
    'max_features': 'sqrt',
    'min_samples_leaf': 3,
    'min_samples_split': 2,
    'n_estimators': 200
}

rf = RandomForestClassifier(**best_params_rf, random_state=0)
rf.fit(train_x, train_y)

train_pred = rf.predict(train_x)
test_pred = rf.predict(test_x)

print("RF best CV score:", grid_rf.best_score_)
print("RF Train F1 score:", f1_score(train_y, train_pred))  # 0.9302207818513267
print("RF Test F1 score:",  f1_score(test_y, test_pred))    # 0.9089823933154282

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
# GB best params: {'learning_rate': 0.01, 'max_depth': 4, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 100}
print("GB best CV score:", grid_gb.best_score_) 
# GB best CV score: 0.7080832611240576

best_gb = grid_gb.best_estimator_
pred_gb = best_gb.predict(test_x)

print(classification_report(test_y, pred_gb))

#               precision    recall  f1-score   support

#            0       0.67      0.46      0.55      1966
#            1       0.63      0.80      0.70      2220

#     accuracy                           0.64      4186
#    macro avg       0.65      0.63      0.62      4186
# weighted avg       0.65      0.64      0.63      4186

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score

best_params_gb = {
    'learning_rate': 0.01,
    'max_depth': 4,
    'min_samples_leaf': 1,
    'min_samples_split': 2,
    'n_estimators': 100
}

gb = GradientBoostingClassifier(**best_params_gb, random_state=0)
gb.fit(train_x, train_y)

train_pred = gb.predict(train_x)
test_pred = gb.predict(test_x)

print("GB best CV score:", grid_gb.best_score_)
print("GB Train F1 score:", f1_score(train_y, train_pred)) # 0.9049144772514418
print("GB Test F1 score:",  f1_score(test_y, test_pred))   # 0.9034166543410738

# 변수 중요도
imp = pd.DataFrame({
    '변수명': train_x.columns,
    '중요도': best_rf.feature_importances_
})

imp = imp.sort_values('중요도', ascending=False)

print(imp.head(20))
#                변수명       중요도
# 0              국가명  0.135227
# 3               직업  0.098294
# 2               연령  0.087804
# 16      신규OTT등장시행동  0.081628
# 11    하루평균이용시간(주중)  0.075280
# 12    하루평균이용시간(주말)  0.075119
# 7   OTT월지불금액_USD구간  0.071230
# 4             가구원수  0.060936
# 8          OTT이용빈도  0.057477
# 13    주이용기기(OTT한정)  0.051946
# 5    가구월평균소득_USD구간  0.038887
# 15      OTT개수에대한생각  0.035637
# 14            동반시청  0.035591
# 1               성별  0.029453
# 6           자녀동거여부  0.023628
# 10        이용장소(주말)  0.023206
# 9         이용장소(주중)  0.018658ㅂ