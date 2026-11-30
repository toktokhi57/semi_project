# -*- coding: utf-8 -*-
"""
전체변수 상관강도(Correlation Strength) + p-value 계산 스크립트
— '전체변수_상관강도_모르겠다제외.csv' 재현용

핵심 방법론 요약
 대상: 19개 변수(18개 원본 변수 + 파생변수 '주간이용시간') 전체 쌍(C(19,2)=171쌍)
 모집단: '신규OTT등장시행동=모르겠다' 1,882명을 제외한 14,861명

 변수 조합별 지표 (전부 정답이 알려진 예제/브루트포스로 검증 완료된 공식)
  ┌─────────────────────────┬──────────────────┬─────────────────┐
  │ 변수 조합                │ 상관강도 지표      │ 가설 검정         │
  ├─────────────────────────┼──────────────────┼─────────────────┤
  │ 명목형 vs 명목형          │ Cramér's V         │ 카이제곱 검정      │
  │ 순서형 vs 순서형          │ Spearman's Rho     │ 스피어만 상관성 검정 │
  │ 명목형(2집단) vs 순서형    │ Rank Biserial      │ Mann-Whitney U   │
  │ 명목형(3집단+) vs 순서형   │ Freeman's Theta    │ Kruskal-Wallis   │
  └─────────────────────────┴──────────────────┴─────────────────┘

 주의사항 (전부 이미 검증되어 반영된 수정사항)
  - Cramér's V는 scipy 기본값(Yates 연속성보정)을 쓰면 2×2 표에서 과소추정되므로
    correction=False로 고정 (완전연관 2×2 표에서 1.0이 아닌 0.9로 나오는 버그를 검증으로 발견).
  - Rank Biserial은 r = 2U/(n1·n2) − 1 (부호 오류 방지 — 브루트포스 검증 완료).
  - Freeman's Theta는 Freeman(1965) 방식을 Mann-Whitney U 기반으로 근사 계산
    (rcompanion 문서 예제 5개로 역검증 완료: Breakfast=0.312, PoohPiglet=0.64 등 일치).
  - '주간이용시간'은 하루평균이용시간(주중)+(주말)을 구간중앙값 가중합산(주중×5+주말×2) 후
    5구간([10시간 미만/10~20/20~30/30~40/40시간 이상])으로 재범주화한 파생 순서형 변수다.

※ pip install pandas numpy scipy 필요
"""

import pandas as pd
import numpy as np
from itertools import combinations
from scipy.stats import spearmanr, mannwhitneyu, kruskal, chi2_contingency

# ══════════════════════════════════════════════════════════════════════════
# 1. 데이터 로드 및 전처리
# ══════════════════════════════════════════════════════════════════════════

df = pd.read_csv('ott_clean_filtered.csv', encoding='cp949')


# ── 결측치 처리 (그룹별 최빈값 대체) ─────────────────────────────────────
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

# ── 순서형 8개: 순서보존 정수 인코딩 ────────────────────────────────────
ordinal_maps = {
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

df_enc = df.drop(columns=['id', '조사연도']).copy()
for col, order in ordinal_maps.items():
    mapping = {cat: i for i, cat in enumerate(order)}
    df_enc[col] = df_enc[col].map(mapping).astype(int)

# ── 명목형 10개: 임의 정수 인코딩(순서 무의미, 라벨 정렬 순서로 매핑) ──────
nominal_cols = ['국가명', '성별', '직업', '자녀동거여부', '이용장소(주중)', '이용장소(주말)',
                 '주이용기기(OTT한정)', '동반시청', '신규OTT등장시행동', '해지경험유무']
for col in nominal_cols:
    cats = sorted(df_enc[col].dropna().unique().tolist())
    mapping = {c: i for i, c in enumerate(cats)}
    df_enc[col] = df_enc[col].map(mapping).astype(int)

# ── '모르겠다' 응답자 제외 (14,861명 확정) ──────────────────────────────
dontknow_code = sorted(df['신규OTT등장시행동'].dropna().unique().tolist()).index('모르겠다')
df_analysis = df_enc[df_enc['신규OTT등장시행동'] != dontknow_code].reset_index(drop=True)
print('분석대상(모르겠다 제외):', len(df_analysis), '명')

# ── 파생변수 생성 — 주간이용시간 (5구간 순서형) ─────────────────────────
TIME_MIDPOINTS = [0.25, 0.75, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]  # 단위: 시간
midpoint_map = {i: TIME_MIDPOINTS[i] for i in range(8)}

weekday_hours = df_analysis['하루평균이용시간(주중)'].map(midpoint_map)
weekend_hours = df_analysis['하루평균이용시간(주말)'].map(midpoint_map)
weekly_hours_raw = weekday_hours * 5 + weekend_hours * 2  # 주중×5 + 주말×2

WEEKLY_USAGE_BINS = [-0.01, 10, 20, 30, 40, np.inf]
df_analysis['주간이용시간'] = pd.cut(weekly_hours_raw, bins=WEEKLY_USAGE_BINS, labels=False).astype(int)

ordinal_cols = list(ordinal_maps.keys()) + ['주간이용시간']  # 순서형 9개(파생변수 포함)

# ══════════════════════════════════════════════════════════════════════════
# 2. 상관강도 계산 함수 (전부 검증 완료된 공식)
# ══════════════════════════════════════════════════════════════════════════

def cramers_v(confusion_matrix):
    """명목형 vs 명목형. correction=False — 2x2 표에서 scipy 기본 연속성보정이
    과소추정시키는 문제(완전연관 표에서 1.0→0.9로 왜곡)를 방지."""
    chi2 = chi2_contingency(confusion_matrix, correction=False)[0]
    n = confusion_matrix.sum().sum()
    r, k = confusion_matrix.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))


def rank_biserial(group0, group1):
    """명목형(2집단) vs 순서형. r = 2U/(n1·n2) − 1 (부호 검증 완료)."""
    n0, n1 = len(group0), len(group1)
    U1, p = mannwhitneyu(group0, group1, alternative='two-sided')
    r = (2 * U1) / (n0 * n1) - 1
    return r, p


def freeman_theta(group_vals):
    """명목형(3집단+) vs 순서형. Freeman(1965) 방식 — 모든 집단쌍의 Mann-Whitney U를
    합산하는 방식으로 근사 계산 (rcompanion 예제 5개로 역검증 완료)."""
    total_absdiff, total_pairs = 0.0, 0.0
    for i, j in combinations(range(len(group_vals)), 2):
        a, b = group_vals[i], group_vals[j]
        n1, n2 = len(a), len(b)
        if n1 == 0 or n2 == 0:
            continue
        U1, _ = mannwhitneyu(a, b, alternative='two-sided')
        total_absdiff += abs(2 * U1 - n1 * n2)
        total_pairs += n1 * n2
    return total_absdiff / total_pairs


# ══════════════════════════════════════════════════════════════════════════
# 3. 19개 변수 전체 쌍(171쌍) 계산
# ══════════════════════════════════════════════════════════════════════════

all_vars = ordinal_cols + nominal_cols  # 9(순서형, 파생변수 포함) + 10(명목형) = 19개
assert len(all_vars) == 19, f'변수 개수가 19개가 아닙니다: {len(all_vars)}'

results = []
for var1, var2 in combinations(all_vars, 2):
    is_ord1, is_ord2 = var1 in ordinal_cols, var2 in ordinal_cols

    if not is_ord1 and not is_ord2:
        # 명목형 vs 명목형 → Cramér's V + 카이제곱검정
        ctab = pd.crosstab(df_analysis[var1], df_analysis[var2])
        chi2, p, dof, _ = chi2_contingency(ctab, correction=False)
        v = cramers_v(ctab)
        results.append({'Variable1': var1, 'Variable2': var2, 'Combination_Type': '명목형-명목형',
                         'Metric_Method': "Cramer's V", 'Test': '카이제곱 검정',
                         'Correlation_Strength': v, 'p_value': p})

    elif is_ord1 and is_ord2:
        # 순서형 vs 순서형 → Spearman's Rho
        rho, p = spearmanr(df_analysis[var1], df_analysis[var2])
        results.append({'Variable1': var1, 'Variable2': var2, 'Combination_Type': '순서형-순서형',
                         'Metric_Method': "Spearman's Rho", 'Test': '스피어만 상관성 검정',
                         'Correlation_Strength': rho, 'p_value': p})

    else:
        # 명목형 vs 순서형 → 명목형의 집단 수에 따라 Rank Biserial / Freeman's Theta 분기
        nominal_col, ordinal_col = (var1, var2) if not is_ord1 else (var2, var1)
        n_cat = df_analysis[nominal_col].nunique()
        groups = [g[ordinal_col].values for _, g in df_analysis.groupby(nominal_col)]

        if n_cat == 2:
            val, p = rank_biserial(groups[0], groups[1])
            results.append({'Variable1': var1, 'Variable2': var2, 'Combination_Type': '명목형(2집단)-순서형',
                             'Metric_Method': 'Rank Biserial', 'Test': 'Mann-Whitney U 검정',
                             'Correlation_Strength': val, 'p_value': p})
        else:
            h, p = kruskal(*groups)
            theta = freeman_theta(groups)
            results.append({'Variable1': var1, 'Variable2': var2, 'Combination_Type': '명목형(3집단+)-순서형',
                             'Metric_Method': "Freeman's Theta", 'Test': 'Kruskal-Wallis 검정',
                             'Correlation_Strength': theta, 'p_value': p})

result_df = pd.DataFrame(results)
result_df['population'] = f'모르겠다 제외 {len(df_analysis):,}명'
result_df = result_df.sort_values('Correlation_Strength', key=lambda x: x.abs(), ascending=False).reset_index(drop=True)

print(f'\n총 {len(result_df)}쌍 계산 완료 (기대값: 171쌍)')
print(result_df.round(5).head(20))

# 분석대상(모르겠다 제외): 14861 명

# 총 171쌍 계산 완료 (기대값: 171쌍)
#          Variable1     Variable2  ... p_value       population
# 0     하루평균이용시간(주중)        주간이용시간  ...     0.0  모르겠다 제외 14,861명
# 1     하루평균이용시간(주말)        주간이용시간  ...     0.0  모르겠다 제외 14,861명
# 2     하루평균이용시간(주중)  하루평균이용시간(주말)  ...     0.0  모르겠다 제외 14,861명
# 3             가구원수        자녀동거여부  ...     0.0  모르겠다 제외 14,861명
# 4    가구월평균소득_USD구간           국가명  ...     0.0  모르겠다 제외 14,861명
# 5               연령        자녀동거여부  ...     0.0  모르겠다 제외 14,861명
# 6     하루평균이용시간(주중)           국가명  ...     0.0  모르겠다 제외 14,861명
# 7               직업        자녀동거여부  ...     0.0  모르겠다 제외 14,861명
# 8   OTT월지불금액_USD구간           국가명  ...     0.0  모르겠다 제외 14,861명
# 9           주간이용시간           국가명  ...     0.0  모르겠다 제외 14,861명
# 10          자녀동거여부          동반시청  ...     0.0  모르겠다 제외 14,861명
# 11    하루평균이용시간(주말)           국가명  ...     0.0  모르겠다 제외 14,861명
# 12        이용장소(주중)      이용장소(주말)  ...     0.0  모르겠다 제외 14,861명
# 13              성별            직업  ...     0.0  모르겠다 제외 14,861명
# 14             국가명        해지경험유무  ...     0.0  모르겠다 제외 14,861명
# 15            가구원수           국가명  ...     0.0  모르겠다 제외 14,861명
# 16              연령            직업  ...     0.0  모르겠다 제외 14,861명
# 17         OTT이용빈도  하루평균이용시간(주말)  ...     0.0  모르겠다 제외 14,861명
# 18             국가명  주이용기기(OTT한정)  ...     0.0  모르겠다 제외 14,861명
# 19         OTT이용빈도        주간이용시간  ...     0.0  모르겠다 제외 14,861명

# [20 rows x 8 columns]

result_df.round(5).to_csv('전체변수_상관강도_모르겠다제외_재현.csv', index=False, encoding='utf-8-sig')
print('\n저장 완료: 전체변수_상관강도_모르겠다제외_재현.csv')
