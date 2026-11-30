# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import scipy.stats as stats

df = pd.read_csv('ott_clean_filtered.csv', encoding='cp949')

# 모순 응답 제거
contradiction_mask = (df['가구원수'] == '1명') & (df['자녀동거여부'] == '예')
df = df[~contradiction_mask].reset_index(drop=True)

# 결측치 처리
df['가구원수'] = df.groupby(['연령', '자녀동거여부'])['가구원수'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x)
df['가구월평균소득_USD구간'] = df.groupby('직업')['가구월평균소득_USD구간'].transform(
    lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x)

df_clean = df[df['신규OTT등장시행동'] != '모르겠다'].copy().reset_index(drop=True)

df_clean['전환의향_이진'] = df_clean['신규OTT등장시행동'].apply(lambda x: 1 if x in ['추가구독','교체구독'] else 0)
df_clean['해지경험_이진'] = df_clean['해지경험유무'].apply(lambda x: 1 if x=='예' else 0)
df_clean['피로도_이진'] = df_clean['OTT개수에대한생각'].apply(lambda x: 1 if x in ['많다','매우많다'] else 0)

SEG_2VAR_LABELS = {(1,0):'SEG2_A',(1,1):'SEG2_B',(0,0):'SEG2_C',(0,1):'SEG2_D'}
SEG_3VAR_LABELS = {(1,0,0):'SEG3_A',(1,0,1):'SEG3_B',(1,1,0):'SEG3_C',(1,1,1):'SEG3_D',
                    (0,0,0):'SEG3_E',(0,0,1):'SEG3_F',(0,1,0):'SEG3_G',(0,1,1):'SEG3_H'}
df_clean['Segment_2var'] = df_clean.apply(lambda r: SEG_2VAR_LABELS[(r['전환의향_이진'],r['해지경험_이진'])], axis=1)
df_clean['Segment_3var'] = df_clean.apply(lambda r: SEG_3VAR_LABELS[(r['전환의향_이진'],r['해지경험_이진'],r['피로도_이진'])], axis=1)

ORDINAL_MAPS = {
    '연령': ['15-19','20-24','25-29','30-34','35-39','40-44','45-49','50-54'],
    '가구원수': ['1명','2명','3명','4명','5명 이상'],
    '가구월평균소득_USD구간': ['USD 3,000미만','USD 3,000-4,999','USD 5,000-7,999','USD 8,000-11,999','USD 12,000-19,999','USD 20,000이상'],
    'OTT월지불금액_USD구간': ['USD 5미만','USD 5-9','USD 10-14','USD 15-19','USD 20-29','USD 30이상'],
    'OTT이용빈도': ['그외','주1-2일','주3-4일','주5-6일','매일'],
    '하루평균이용시간(주중)': ['30분 미만','30분~1시간 미만','1시간~2시간','2시간~3시간 미만','3시간~4시간 미만','4시간~5시간 미만','5시간~6시간','6시간 이상'],
    '하루평균이용시간(주말)': ['30분 미만','30분~1시간 미만','1시간~2시간','2시간~3시간 미만','3시간~4시간 미만','4시간~5시간 미만','5시간~6시간','6시간 이상'],
    'OTT개수에대한생각': ['매우적다','적다','적당하다','많다','매우많다'],
}
NOMINAL_COLS_FULL = ['국가명','성별','직업','자녀동거여부','이용장소(주중)','이용장소(주말)','주이용기기(OTT한정)','동반시청']

for col, order in ORDINAL_MAPS.items():
    mapping = {c:i for i,c in enumerate(order)}
    df_clean[col+'__ord'] = df_clean[col].map(mapping)


def cramers_v(chi2, n, r, k):
    return np.sqrt(chi2 / (n * (min(r-1, k-1))))


def cramers_v_bias_corrected(chi2, n, r, k):
    # Bergsma (2013) 보정판 Cramer's V
    phi2 = chi2 / n
    phi2corr = max(0, phi2 - (r-1)*(k-1)/(n-1))
    rcorr = r - (r-1)**2/(n-1)
    kcorr = k - (k-1)**2/(n-1)
    denom = min(rcorr-1, kcorr-1)
    return np.sqrt(phi2corr/denom) if denom > 0 else np.nan


def kruskal_epsilon_sq(H, n, k):
    val = (H - (k - 1)) / (n - k)
    return max(0, val)


def strength_label(v):
    if v < 0.10: return '거의없음'
    elif v < 0.20: return '약함'
    elif v < 0.30: return '보통'
    elif v < 0.40: return '다소강함'
    else: return '강함'


def run_association(seg_col, exclude_ordinal=(), exclude_nominal=()):
    seg = df_clean[seg_col]
    n = len(df_clean)
    k = seg.nunique()
    rows = []

    for col in [c for c in NOMINAL_COLS_FULL if c not in exclude_nominal]:
        ct = pd.crosstab(df_clean[col], seg)
        chi2, p, dof, exp = stats.chi2_contingency(ct)
        r = ct.shape[0]
        v = cramers_v(chi2, n, r, k)
        v_bc = cramers_v_bias_corrected(chi2, n, r, k)
        rows.append({'변수': col, '변수타입': '명목형', '검정': "Chi-square", '통계량': chi2,
                     'p_value': p, "Cramér's V": v, "Cramér's V(보정)": v_bc, '강도': strength_label(v_bc)})

    for col, order in ORDINAL_MAPS.items():
        if col in exclude_ordinal:
            continue
        ordcol = col + '__ord'
        groups = [g[ordcol].dropna().values for _, g in df_clean.groupby(seg_col)]
        H, p = stats.kruskal(*groups)
        eps2 = kruskal_epsilon_sq(H, n, k)
        eff = np.sqrt(eps2)  # effect size in correlation-like scale (0~1)
        rows.append({'변수': col, '변수타입': '순서형', '검정': 'Kruskal-Wallis', '통계량': H,
                     'p_value': p, "Cramér's V": np.nan, "Cramér's V(보정)": eff, '강도': strength_label(eff)})

    out = pd.DataFrame(rows).sort_values("Cramér's V(보정)", ascending=False).reset_index(drop=True)
    return out


print('='*90)
print('[Segment_2var] 독립변수와의 연관성 (p-value & 상관강도)')
print('='*90)
res2 = run_association('Segment_2var')  # 2var는 신규OTT등장시행동/해지경험유무만 라벨원료 (둘다 애초에 목록에 없음)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 160)
print(res2.round(4).to_string(index=False))

print()
print('='*90)
print('[Segment_3var] 독립변수와의 연관성 (p-value & 상관강도)')
print('='*90)
res3 = run_association('Segment_3var', exclude_ordinal=['OTT개수에대한생각'])  # 3var는 피로도까지 라벨원료라 순환 방지 위해 제외
print(res3.round(4).to_string(index=False))

res2.to_csv('segment2var_association.csv', index=False, encoding='utf-8-sig')
res3.to_csv('segment3var_association.csv', index=False, encoding='utf-8-sig')
print('\n저장 완료: segment2var_association.csv, segment3var_association.csv')
