# ============================================================
# OTT 데이터 모델링
# Target 1: 해지경험유무 (이진분류)
# Target 2: 신규OTT등장시행동 (이진분류 — 구독의향 있음/없음)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'   # Windows
# matplotlib.rcParams['font.family'] = 'AppleGothic'  # Mac
matplotlib.rcParams['axes.unicode_minus'] = False

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score, f1_score,
    ConfusionMatrixDisplay, roc_curve
)
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# 1. 데이터 로드
# ============================================================

df = pd.read_csv('ott_encoded_final.csv', low_memory=False)

# bool → int 변환
bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)

print(f"[데이터] {df.shape}")


# ============================================================
# 2. 데이터 분리
# ============================================================

# 공통 제거 컬럼
drop_base = [
    'id', '조사연도', '해지경험유무',
    '신규OTT등장시행동_교체구독', '신규OTT등장시행동_구독안함',
    '신규OTT등장시행동_모르겠다', '신규OTT등장시행동_추가구독'
]

# ── Target 1: 해지경험유무
X1 = df.drop(columns=drop_base)
y1 = df['해지경험유무']

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42, stratify=y1
)
print(f"\n[Target 1] 해지경험유무")
print(f"  Train: {X1_train.shape} / Test: {X1_test.shape}")
print(f"  클래스 비율 → 0(아니오):{(y1==0).sum()} / 1(예):{(y1==1).sum()}")

# ── Target 2: 신규OTT등장시행동 (모르겠다 제거)
#   추가구독 + 교체구독 → 1(구독의향 있음) / 구독안함 → 0
df_t2 = df[df['신규OTT등장시행동_모르겠다'] == 0].copy().reset_index(drop=True)
y2 = (
    df_t2['신규OTT등장시행동_추가구독'] |
    df_t2['신규OTT등장시행동_교체구독']
).astype(int)
X2 = df_t2.drop(columns=drop_base)

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=y2
)
print(f"\n[Target 2] 신규OTT등장시행동 (모르겠다 {(df['신규OTT등장시행동_모르겠다']==1).sum()}건 제거)")
print(f"  Train: {X2_train.shape} / Test: {X2_test.shape}")
print(f"  클래스 비율 → 0(구독안함):{(y2==0).sum()} / 1(구독의향):{(y2==1).sum()}")


# ============================================================
# 3. 모델 정의
# ============================================================

# 로지스틱 회귀용 스케일러 (Target 1 / 2 각각)
scaler1 = StandardScaler()
X1_tr_sc = scaler1.fit_transform(X1_train)
X1_te_sc = scaler1.transform(X1_test)

scaler2 = StandardScaler()
X2_tr_sc = scaler2.fit_transform(X2_train)
X2_te_sc = scaler2.transform(X2_test)

models = {
    'LogisticRegression': {
        't1': (LogisticRegression(max_iter=1000, random_state=42), X1_tr_sc, X1_te_sc),
        't2': (LogisticRegression(max_iter=1000, random_state=42), X2_tr_sc, X2_te_sc),
    },
    'RandomForest': {
        't1': (RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1), X1_train, X1_test),
        't2': (RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1), X2_train, X2_test),
    },
}


# ============================================================
# 4. 학습 및 평가
# ============================================================

results = {}

for target_key, y_tr, y_te, label in [
    ('t1', y1_train, y1_test, 'Target1 해지경험유무'),
    ('t2', y2_train, y2_test, 'Target2 신규OTT행동'),
]:
    results[target_key] = {}
    print(f"\n{'='*55}")
    print(f"[{label}]")
    print(f"{'='*55}")

    for mname, targets in models.items():
        model, X_tr, X_te = targets[target_key]
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        acc = accuracy_score(y_te, y_pred)
        f1  = f1_score(y_te, y_pred)
        auc = roc_auc_score(y_te, y_prob)

        results[target_key][mname] = {
            'model': model,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'acc': acc, 'f1': f1, 'auc': auc,
        }

        print(f"\n  [{mname}]")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1-Score : {f1:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(f"\n{classification_report(y_te, y_pred, target_names=['0','1'])}")


# ============================================================
# 5. 피처 중요도 (RandomForest)
# ============================================================

print("\n[피처 중요도 — RandomForest Top 10]")
for target_key, X_feat, label in [
    ('t1', X1_train, 'Target1 해지경험유무'),
    ('t2', X2_train, 'Target2 신규OTT행동'),
]:
    rf_model = results[target_key]['RandomForest']['model']
    fi = pd.Series(rf_model.feature_importances_, index=X_feat.columns)
    top10 = fi.sort_values(ascending=False).head(10)
    print(f"\n  [{label}]")
    for feat, imp in top10.items():
        print(f"    {feat:<35} {imp:.4f}")


# ============================================================
# 6. 시각화
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('OTT 이탈/신규구독 예측 모델 평가', fontsize=15, fontweight='bold', y=1.01)

for row_idx, (target_key, X_feat, y_te, label, class_names) in enumerate([
    ('t1', X1_train, y1_test, '해지경험유무', ['아니오(0)', '예(1)']),
    ('t2', X2_train, y2_test, '신규OTT등장시행동', ['구독안함(0)', '구독의향(1)']),
]):
    # ── 혼동 행렬 (RandomForest)
    ax = axes[row_idx][0]
    cm = confusion_matrix(y_te, results[target_key]['RandomForest']['y_pred'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'[{label}] 혼동 행렬 (RF)', fontsize=11)

    # ── ROC Curve (두 모델 비교)
    ax = axes[row_idx][1]
    for mname, color, ls in [('RandomForest','#1A5276','-'), ('LogisticRegression','#D85A30','--')]:
        fpr, tpr, _ = roc_curve(y_te, results[target_key][mname]['y_prob'])
        auc = results[target_key][mname]['auc']
        ax.plot(fpr, tpr, color=color, ls=ls, lw=2, label=f'{mname} (AUC={auc:.3f})')
    ax.plot([0,1],[0,1], 'gray', lw=1, ls=':')
    ax.set_xlabel('False Positive Rate', fontsize=10)
    ax.set_ylabel('True Positive Rate', fontsize=10)
    ax.set_title(f'[{label}] ROC Curve', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ── 피처 중요도 Top 10
    ax = axes[row_idx][2]
    rf_model = results[target_key]['RandomForest']['model']
    fi = pd.Series(rf_model.feature_importances_, index=X_feat.columns)
    top10 = fi.sort_values(ascending=False).head(10)
    colors = ['#1A5276' if i == 0 else '#2E86C1' if i < 3 else '#AED6F1' for i in range(10)]
    ax.barh(range(10), top10.values[::-1], color=colors[::-1])
    ax.set_yticks(range(10))
    ax.set_yticklabels(top10.index[::-1], fontsize=9)
    ax.set_xlabel('Feature Importance', fontsize=10)
    ax.set_title(f'[{label}] RF 피처 중요도 Top 10', fontsize=11)
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('ott_model_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n시각화 저장: ott_model_results.png")


# ============================================================
# 7. 성능 비교표 출력
# ============================================================

rows = []
for target_key, label in [('t1','해지경험유무'), ('t2','신규OTT행동')]:
    for mname in ['LogisticRegression', 'RandomForest']:
        r = results[target_key][mname]
        rows.append({
            'Target': label, 'Model': mname,
            'Accuracy': f"{r['acc']:.4f}",
            'F1-Score': f"{r['f1']:.4f}",
            'ROC-AUC':  f"{r['auc']:.4f}",
        })
summary = pd.DataFrame(rows)
print("\n[모델 성능 비교]")
print(summary.to_string(index=False))
