# ============================================================
# OTT 데이터 전처리 + 인코딩 + 타겟 분리
# 파일: ott_unified_2022_2024_cleaned_euckr.csv
# ============================================================

import pandas as pd
import numpy as np

df = pd.read_csv(
    'ott_unified_2022_2024_cleaned_euckr.csv',
    encoding='euc-kr'
)
print(f"[원본] {df.shape}")  # (17056, 20)


# ============================================================
# 1. 컬럼 제거
# ============================================================
# 이 파일은 이미 정리된 버전이라 아래 컬럼들이 남아 있음
# 노트 기준: 거주지역/최종학력/가구구성형태/유료방송/장르별이용빈도 등
# 은 이미 제거된 상태 → 현재 파일에서 제거할 컬럼 없음
# (만약 원본 파일 사용 시 아래 주석 해제)

# DROP_COLS = [
#     '거주지역', '최종학력', '가구구성형태',
#     '가구월평균소득',        # USD구간만 남김
#     '주이용기기',            # (OTT한정) 컬럼만 남김
#     'OTT월지불금액',         # USD구간만 남김
#     # 기기별이용빈도 관련 (주이용기기 제외 전부)
#     '기기별이용빈도_스마트폰', '기기별이용빈도_TV',
#     '기기별이용빈도_PC노트북', '기기별이용빈도_태블릿',
#     '기기별이용빈도_콘솔', '기기별이용빈도_기타',
#     # 기기별이용시간 전부
#     '스마트폰이용시간(주중)', '스마트폰이용시간(주말)',
#     'TV이용시간(주중)', 'TV이용시간(주말)',
#     'PC노트북이용시간(주중)', 'PC노트북이용시간(주말)',
#     '태블릿이용시간(주중)', '태블릿이용시간(주말)',
#     # 유료방송 관련 전부
#     '유료방송가입여부', '유료방송통한OTT이용여부',
#     '유료방송월지불금액', '유료방송월지불금액_구간', '유료방송월지불금액_USD구간',
#     # 장르별OTT이용빈도 이후 전부
#     '장르별OTT이용빈도(드라마)', '장르별OTT이용빈도(영화)',
#     '장르별OTT이용빈도(예능)', '무료이용빈도(드라마)',
#     '무료이용빈도(영화)', '무료이용빈도(예능)',
#     '무료이용빈도(음악)', '무료이용빈도(애니메이션)',
#     '한국콘텐츠_드라마이용빈도', '한국콘텐츠_영화이용빈도',
#     '한국콘텐츠_예능이용빈도', '한국콘텐츠_음악이용빈도',
#     '한국콘텐츠_즉시시청욕구', '한국콘텐츠_통합플랫폼희망',
#     '한국전문OTT선호요금제',
# ]
# df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
# print(f"[컬럼 제거 후] {df.shape}")


# ============================================================
# 2. 결측치 처리
# ============================================================

# ── 2-1. 하루평균이용시간(주중/주말) 결측 → 행 삭제
df = df[
    df['하루평균이용시간(주중)'].notna() &
    (df['하루평균이용시간(주중)'].astype(str).str.strip() != '') &
    df['하루평균이용시간(주말)'].notna() &
    (df['하루평균이용시간(주말)'].astype(str).str.strip() != '')
].copy()

# ── 2-2. OTT개수에대한생각 결측 → 행 삭제
df = df[
    df['OTT개수에대한생각'].notna() &
    (df['OTT개수에대한생각'].astype(str).str.strip() != '')
].copy()

df = df.reset_index(drop=True)
print(f"[결측 행 삭제 후] {df.shape}")  # 목표: 17,057행


# ============================================================
# 3. 전처리 — 결측값 대체 (imputation)
# ============================================================

# ── 3-1. 가구원수 결측 → 연령 + 자녀동거여부 groupby 최빈값 대체
def mode_fill(df, target_col, group_cols):
    """groupby 최빈값으로 결측 대체"""
    df = df.copy()
    mode_map = (
        df.dropna(subset=[target_col])
          .groupby(group_cols)[target_col]
          .agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else np.nan)
    )
    def fill_row(row):
        if pd.isna(row[target_col]):
            key = tuple(row[g] for g in group_cols)
            try:
                return mode_map.loc[key]
            except KeyError:
                return row[target_col]
        return row[target_col]
    df[target_col] = df.apply(fill_row, axis=1)
    return df

df = mode_fill(df, '가구원수', ['연령', '자녀동거여부'])
print(f"가구원수 결측 잔여: {df['가구원수'].isnull().sum()}")

# ── 3-2. 가구월평균소득_USD구간 결측 → 직업 groupby 최빈값 대체
df = mode_fill(df, '가구월평균소득_USD구간', ['직업'])
print(f"가구월평균소득_USD구간 결측 잔여: {df['가구월평균소득_USD구간'].isnull().sum()}")

print(f"[전처리 완료] {df.shape}")


# ============================================================
# 4. 인코딩
# ============================================================

df_enc = df.copy()

# ── 4-1. 이진 인코딩
df_enc['성별']            = df_enc['성별'].map({'남': 0, '여': 1})
df_enc['자녀동거여부']     = df_enc['자녀동거여부'].map({'아니오': 0, '예': 1})
df_enc['해지경험유무']     = df_enc['해지경험유무'].map({'아니오': 0, '예': 1})

# ── 4-2. 라벨 인코딩 (순서형)

# 연령
age_order = ['15-19','20-24','25-29','30-34','35-39','40-44','45-49','50-54','그외']
df_enc['연령'] = df_enc['연령'].map({v: i for i, v in enumerate(age_order)})

# OTT이용빈도 (노트 지정값: 그외=0, 주1-2=1, 주3-4=3, 주5-6=5, 매일=7)
df_enc['OTT이용빈도'] = df_enc['OTT이용빈도'].map(
    {'그외': 0, '주1-2일': 1, '주3-4일': 3, '주5-6일': 5, '매일': 7}
)

# 하루평균이용시간 (주중/주말)
time_order = ['30분 미만','30분~1시간 미만','1시간~2시간',
              '2시간~3시간 미만','3시간~4시간 미만',
              '4시간~5시간 미만','5시간~6시간','6시간 이상']
df_enc['하루평균이용시간(주중)'] = df_enc['하루평균이용시간(주중)'].map(
    {v: i for i, v in enumerate(time_order)}
)
df_enc['하루평균이용시간(주말)'] = df_enc['하루평균이용시간(주말)'].map(
    {v: i for i, v in enumerate(time_order)}
)

# 가구원수 (5명 이상=5, 나머지 수치형)
df_enc['가구원수'] = df_enc['가구원수'].map(
    {'1명': 1, '2명': 2, '3명': 3, '4명': 4, '5명 이상': 5}
)

# 가구월평균소득_USD구간
income_order = ['USD 3,000미만','USD 3,000-4,999','USD 5,000-7,999',
                'USD 8,000-11,999','USD 12,000-19,999','USD 20,000이상']
df_enc['가구월평균소득_USD구간'] = df_enc['가구월평균소득_USD구간'].map(
    {v: i for i, v in enumerate(income_order)}
)

# OTT월지불금액_USD구간
fee_order = ['모르겠다','USD 5미만','USD 5-9',
             'USD 10-14','USD 15-19','USD 20-29','USD 30이상']
df_enc['OTT월지불금액_USD구간'] = df_enc['OTT월지불금액_USD구간'].map(
    {v: i for i, v in enumerate(fee_order)}
)

# OTT개수에대한생각 (노트 지정: 적당하다=3, 많다/적다=2, 매우많다/매우적다=1)
df_enc['OTT개수에대한생각'] = df_enc['OTT개수에대한생각'].map(
    {'적당하다': 3, '많다': 2, '적다': 2, '매우많다': 1, '매우적다': 1}
)

# ── 4-3. 신규OTT등장시행동 — X 피처용 순서 인코딩 (노트 지정값)
#   교체구독=4, 추가구독=3, 모르겠다=2, 구독안함=1
df_enc['신규OTT등장시행동_score'] = df_enc['신규OTT등장시행동'].map(
    {'교체구독': 4, '추가구독': 3, '모르겠다': 2, '구독안함': 1}
)

# ── 4-4. 원핫 인코딩 (순서 없는 명목형)
ohe_cols = ['국가명','직업','이용장소(주중)','이용장소(주말)',
            '주이용기기(OTT한정)','동반시청']

df_enc = pd.get_dummies(df_enc, columns=ohe_cols, drop_first=False, dummy_na=False)

print(f"\n[인코딩 완료] {df_enc.shape}")
print("\n결측 잔여:")
null_left = df_enc.isnull().sum()
print(null_left[null_left > 0] if null_left.sum() > 0 else "  없음 ✓")


# ============================================================
# 5. 타겟 분리
# ============================================================

# ── 5-1. Target 1 : 해지경험유무 (이진분류)
y1 = df_enc['해지경험유무'].copy()
print(f"\n[Target 1] 해지경험유무\n{y1.value_counts()}")

# ── 5-2. Target 2 : 신규OTT등장시행동 (이진분류 — 모르겠다 제거)
#   추가구독 + 교체구독 → 1 (구독 의향 있음)
#   구독안함            → 0 (구독 의향 없음)
#   모르겠다            → 제거
df_t2 = df_enc[df_enc['신규OTT등장시행동'] != '모르겠다'].copy()
df_t2 = df_t2.reset_index(drop=True)

y2 = df_t2['신규OTT등장시행동'].map(
    {'추가구독': 1, '교체구독': 1, '구독안함': 0}
)
print(f"\n[Target 2] 신규OTT등장시행동 (모르겠다 제거 후 {len(df_t2)}행)")
print(y2.value_counts())

# ── 5-3. 피처(X) 분리
# 제거 컬럼: id, 조사연도, 타겟 2개, 신규OTT원본, score 컬럼
drop_for_X = [
    'id', '조사연도',
    '해지경험유무',
    '신규OTT등장시행동',
    '신규OTT등장시행동_score',
]

X = df_enc.drop(columns=[c for c in drop_for_X if c in df_enc.columns])
X2 = df_t2.drop(columns=[c for c in drop_for_X if c in df_t2.columns])

print(f"\n[X shape (Target1용)] {X.shape}")
print(f"[X shape (Target2용)] {X2.shape}")
print(f"\n[X 컬럼 목록]")
for c in X.columns:
    print(f"  {c}: {X[c].dtype}")


# ============================================================
# 6. 저장
# ============================================================

df_enc.to_csv('ott_encoded_final.csv', index=False, encoding='utf-8-sig')
X.to_csv('ott_X_target1.csv', index=False, encoding='utf-8-sig')
X2.to_csv('ott_X_target2.csv', index=False, encoding='utf-8-sig')
y1.to_csv('ott_y_target1.csv', index=False, encoding='utf-8-sig')
y2.to_csv('ott_y_target2.csv', index=False, encoding='utf-8-sig')

print("\n저장 완료:")
print("  ott_encoded_final.csv  — 전체 인코딩 완료")
print("  ott_X_target1.csv      — X (해지경험유무용)")
print("  ott_X_target2.csv      — X (신규OTT행동용, 모르겠다 제거)")
print("  ott_y_target1.csv      — y1 해지경험유무 (0/1)")
print("  ott_y_target2.csv      — y2 신규OTT등장시행동 (0/1)")
