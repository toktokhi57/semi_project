# -*- coding: utf-8 -*-

import pandas as pd
df = pd.read_csv('ott_clean_filtered.csv', encoding = 'cp949')

# '가구원수', '가구월평균소득_USD구간' 전처리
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
print('가구원수 결측치:', df['가구원수'].isnull().sum()) # 가구원수 결측치: 0
print('가구월평균소득_USD구간 결측치:', df['가구월평균소득_USD구간'].isnull().sum()) # 가구월평균소득_USD구간 결측치: 0


# X, y 분리 
X = df.drop(columns = ['해지경험유무', 'id', '조사연도'])
y = df['해지경험유무']

# target 변수 ('해지경험유무') 인코딩
y = y.map({'예':1, '아니오':0}).astype('int')

# 'OTT개수에대한생각' 컬럼 인코딩
X['OTT개수에대한생각'] = X['OTT개수에대한생각'].map({'매우많다' : 1, '매우적다' : 1, '많다' : 2, '적다':2, '적당하다':3}).astype('object')
X['OTT개수에대한생각'] = X['OTT개수에대한생각'].map({'매우많다' : 1, '매우적다' : 1, '많다' : 2, '적다':2, '적당하다':3})

# 원핫인코딩
X.columns
nominal_cols = ['성별', '국가명', '직업', '주이용기기(OTT한정)', '자녀동거여부', '이용장소(주중)', '이용장소(주말)', '주이용기기(OTT한정)', '동반시청']

X_onehot = pd.get_dummies(
    X,
    columns=nominal_cols,
    drop_first=True
)

X_onehot.info() # 순서형인코딩 할 컬럼들 : 연령, 가구원수, 가구월평균소득_USD구간,OTT월지불금액_USD구간, OTT이용빈도, 하루평균이용시간(주중), 하루평균이용시간(주말), 신규OTT등장시행동

# 순서형인코딩 (직접 매핑)
X_onehot['연령'] = X_onehot['연령'].map({'15-19':0, '20-24':1, '25-29':2, '30-34':3, '35-39':4, '40-44':5, '45-49':6, '50-54':7})

X_onehot['가구원수'] = X_onehot['가구원수'].map({'1명':0, '2명':1, '3명':2, '4명':3, '5명 이상':4})

X_onehot['가구월평균소득_USD구간'] = X_onehot['가구월평균소득_USD구간'].map({'USD 3,000미만' : 0, 'USD 3,000-4,999' : 1, 'USD 5,000-7,999' : 2, 
                                                           'USD 8,000-11,999' : 3, 'USD 12,000-19,999' : 4, 'USD 20,000이상' : 5})

X_onehot['OTT월지불금액_USD구간'] = X_onehot['OTT월지불금액_USD구간'].map({'USD 5미만':0, 'USD 5-9':1, 'USD 10-14':2, 'USD 15-19':3,
                                                             'USD 20-29':4, 'USD 30이상' : 5})

X_onehot['OTT이용빈도'].unique()
X_onehot['OTT이용빈도'] = X_onehot['OTT이용빈도'].map({'그외':0, '주1-2일':1, '주3-4일':2, '주5-6일':3, '매일':4})

X_onehot['하루평균이용시간(주중)'].unique()
X_onehot['하루평균이용시간(주중)'] = X_onehot['하루평균이용시간(주중)'].map({'30분 미만':0, '30분~1시간 미만':1, '1시간~2시간':2, '2시간~3시간 미만':3, '3시간~4시간 미만':4, '4시간~5시간 미만':5, '5시간~6시간':6, '6시간 이상':7})

X_onehot['하루평균이용시간(주말)'].unique()
X_onehot['하루평균이용시간(주말)'] = X_onehot['하루평균이용시간(주말)'].map({'30분 미만':0, '30분~1시간 미만':1, '1시간~2시간':2, '2시간~3시간 미만':3, '3시간~4시간 미만':4, '4시간~5시간 미만':5, '5시간~6시간':6, '6시간 이상':7})

X_onehot['신규OTT등장시행동'].unique()
X_onehot['신규OTT등장시행동'] = X_onehot['신규OTT등장시행동'].map({'구독안함':0, '모르겠다':1, '추가구독':2, '교체구독':3})

X.columns

X_onehot.columns

# train, test 분리
from sklearn.model_selection import train_test_split
train_x, test_x, train_y, test_y = train_test_split(X_onehot, y, random_state=0)

# 스케일링
train_x = train_x.loc[:, ~train_x.columns.duplicated()] # 중복제거
test_x = test_x.loc[:, ~test_x.columns.duplicated()] # 중복제거

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

train_x_sc = scaler.fit_transform(train_x)
test_x_sc = scaler.transform(test_x)

# 로지스틱 회귀 성능
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

m_log = LogisticRegression(
    max_iter=1000,
    random_state=0
)

m_log.fit(train_x_sc, train_y) # LogisticRegression(max_iter=1000, random_state=0)

pred_log = m_log.predict(test_x_sc)

print(classification_report(test_y, pred_log))
#               precision    recall  f1-score   support

#            0       0.65      0.55      0.60      1966
#            1       0.65      0.73      0.69      2220

#     accuracy                           0.65      4186
#    macro avg       0.65      0.64      0.64      4186
# weighted avg       0.65      0.65      0.65      4186

print("train score:", m_log.score(train_x_sc, train_y)) # train score: 0.6454567173687983
print("test score:", m_log.score(test_x_sc, test_y)) # test score: 0.6483516483516484


# SVM 성능
from sklearn.svm import SVC
from sklearn.metrics import classification_report

m_svm = SVC(
    C=1,
    kernel='rbf',
    random_state=0
)

m_svm.fit(train_x_sc, train_y) # SVC(C=1, random_state=0)

pred_svm = m_svm.predict(test_x_sc)

print(classification_report(test_y, pred_svm))
#               precision    recall  f1-score   support

#            0       0.67      0.54      0.60      1966
#            1       0.65      0.77      0.71      2220

#     accuracy                           0.66      4186
#    macro avg       0.66      0.65      0.65      4186
# weighted avg       0.66      0.66      0.66      4186

print("train score:", m_svm.score(train_x_sc, train_y)) # train score: 0.7300310583738154
print("test score:", m_svm.score(test_x_sc, test_y)) # test score: 0.6602962255136168


# 로지스틱회귀 매개변수 튜닝 및 성능
log = LogisticRegression(max_iter=1000, random_state=0)

log_params = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l2'],
    'solver': ['lbfgs']
}

grid_log = GridSearchCV(
    log,
    param_grid=log_params,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_log.fit(train_x_sc, train_y)

print(grid_log.best_params_) # {'C': 0.01, 'penalty': 'l2', 'solver': 'lbfgs'}
print(grid_log.best_score_) # 0.6892294161969136

pred_log = grid_log.best_estimator_.predict(test_x_sc)
print(classification_report(test_y, pred_log))

#               precision    recall  f1-score   support

#            0       0.65      0.55      0.59      1966
#            1       0.65      0.74      0.69      2220

#     accuracy                           0.65      4186
#    macro avg       0.65      0.64      0.64      4186
# weighted avg       0.65      0.65      0.64      4186

from sklearn.linear_model import LogisticRegression

best_params_lr = {
    'C': 0.01,
    'penalty': 'l2',
    'solver': 'lbfgs'
}

lr = LogisticRegression(**best_params_lr, random_state=0)
lr.fit(train_x_sc, train_y)

print("LR best CV score:", grid_lr.best_score_)
print("LR Train score:", lr.score(train_x, train_y))  # 0.5069682248944811
print("LR Test score:",  lr.score(test_x, test_y))    # 0.5117056856187291

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

best_params_lr = {
    'C': 0.01,
    'penalty': 'l2',
    'solver': 'lbfgs'
}

lr = LogisticRegression(**best_params_lr, random_state=0)
lr.fit(train_x_sc, train_y)

train_pred = lr.predict(train_x_sc)
test_pred = lr.predict(test_x_sc)

print("LR best CV score:", grid_lr.best_score_)
print("LR Train F1 score:", f1_score(train_y, train_pred))  # 0.6931063122923588
print("LR Test F1 score:",  f1_score(test_y, test_pred))    # 0.6901052631578948

# SVM 매개변수 튜닝 및 성능
svm = SVC(random_state=0)

svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear'],
    'gamma': ['scale', 0.01, 0.1, 1]
}

grid_svm = GridSearchCV(
    svm,
    param_grid=svm_params,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_svm.fit(train_x_sc, train_y)

print(grid_svm.best_params_) # {'C': 1, 'gamma': 1, 'kernel': 'rbf'
print(grid_svm.best_score_)  # 0.7273744523694298

pred_svm = grid_svm.best_estimator_.predict(test_x_sc)
print(classification_report(test_y, pred_svm))

#               precision    recall  f1-score   support

#            0       0.88      0.20      0.32      1966
#            1       0.58      0.98      0.73      2220

#     accuracy                           0.61      4186
#    macro avg       0.73      0.59      0.52      4186
# weighted avg       0.72      0.61      0.54      4186

from sklearn.svm import SVC

best_params_svm = {
    'C': 1,
    'gamma': 1,
    'kernel': 'rbf'
}

svm = SVC(**best_params_svm, random_state=0)
svm.fit(train_x_sc, train_y)

print("SVM best CV score:", grid_svm.best_score_)
print("SVM Train score:", svm.score(train_x_sc, train_y))  # 0.99896472087282
print("SVM Test score:",  svm.score(test_x_sc, test_y))    # 0.6098901098901099

from sklearn.svm import SVC
from sklearn.metrics import f1_score

best_params_svm = {
    'C': 1,
    'gamma': 1,
    'kernel': 'rbf'
}

svm = SVC(**best_params_svm, random_state=0)
svm.fit(train_x_sc, train_y)

train_pred = svm.predict(train_x_sc)
test_pred = svm.predict(test_x_sc)

print("SVM best CV score:", grid_svm.best_score_)
print("SVM Train F1 score:", f1_score(train_y, train_pred))  # 0.9990383904134921
print("SVM Test F1 score:",  f1_score(test_y, test_pred))    # 0.7262363788767813


