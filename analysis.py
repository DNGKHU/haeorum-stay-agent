import io
import re
import pandas as pd
from typing import Dict, Optional

DEFAULT_PERFORMANCE_CSV = """주차,기간,시안,지출,노출,링크클릭,CTR,예약
1주차,12/01~12/07,A,50000,6800,66,0.97%,1
1주차,12/01~12/07,B,50000,6900,121,1.75%,2
2주차,12/08~12/14,A,50000,7100,70,0.99%,1
2주차,12/08~12/14,B,50000,7050,126,1.79%,2
3주차,12/15~12/21,A,50000,6950,69,0.99%,1
3주차,12/15~12/21,B,50000,6980,127,1.82%,3
4주차,12/22~12/28,A,50000,7200,73,1.01%,1
4주차,12/22~12/28,B,50000,7300,132,1.81%,2
5주차,12/29~12/31,A,50000,6142,60,0.98%,1
5주차,12/29~12/31,B,50000,6157,110,1.79%,2
"""


def get_default_csv_df() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(DEFAULT_PERFORMANCE_CSV))


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    work_df = df.copy()
    work_df.columns = [str(c).strip() for c in work_df.columns]

    target_rules = [
        ("지출", lambda c: "지출" in c or "spend" in c.lower() or ("비용" in c and "당" not in c)),
        ("노출", lambda c: "노출" in c or "impression" in c.lower()),
        ("링크클릭", lambda c: "링크클릭" in c or "linkclick" in c.lower()),
        ("링크클릭", lambda c: "클릭" in c and "률" not in c and "당" not in c),
        ("예약", lambda c: "예약" in c and "당" not in c),
        ("시안", lambda c: c in {"시안", "광고이름", "AdName"} or "시안" in c or ("광고" in c and "세트" not in c)),
        ("주차", lambda c: "주차" in c),
    ]

    rename_map = {}
    assigned_targets = set()
    used_source_cols = set()

    for target_name, matcher in target_rules:
        if target_name in assigned_targets:
            continue
        for col in work_df.columns:
            if col in used_source_cols:
                continue
            compact = col.replace(" ", "")
            if matcher(compact):
                rename_map[col] = target_name
                assigned_targets.add(target_name)
                used_source_cols.add(col)
                break

    work_df = work_df.rename(columns=rename_map)
    work_df = work_df.loc[:, ~work_df.columns.duplicated()]

    if "주차" not in work_df.columns:
        work_df["주차"] = work_df["기간"] if "기간" in work_df.columns else [f"{i+1}구간" for i in range(len(work_df))]

    def extract_variant_code(val_item) -> str:
        s = str(val_item).strip()
        if s in {"A", "B"}:
            return s
        if "A" in s or "해돋이" in s:
            return "A"
        if "B" in s or "오션뷰" in s or "조식" in s:
            return "B"
        return s

    if "시안" in work_df.columns:
        work_df["시안"] = work_df["시안"].apply(extract_variant_code)

    return work_df


def _to_clean_int_series(series: pd.Series) -> pd.Series:
    def parse_cell(val) -> int:
        if pd.isna(val):
            return 0
        cleaned = re.sub(r"[^\d.-]", "", str(val))
        if not cleaned or cleaned in {"-", "."}:
            return 0
        return int(float(cleaned))

    return series.apply(parse_cell)


def _clean_cols(df):
    df = df.copy()
    df.columns = [str(c).replace('\ufeff', '').strip() for c in df.columns]
    return df

def analyze_campaign_performance(
    df: pd.DataFrame,
    existing_booked_rooms: int = 57,
    total_weekday_rooms: int = 115,
    target_occupancy_pct: float = 65.0,
    variant_concepts: Optional[Dict[str, str]] = None
) -> Dict:
    """실제 생성된 시안 컨셉명과 CSV 숫자를 결합해 승자/패자를 동적 판정"""
    work_df = _normalize_columns(df)
    concepts = variant_concepts or {"A": "시안 A 전략", "B": "시안 B 전략"}

    required_cols = ["시안", "지출", "노출", "링크클릭", "예약"]
    missing = [c for c in required_cols if c not in work_df.columns]
    if missing:
        raise ValueError(f"CSV 필수 열 누락: {', '.join(missing)} (현재 열: {list(df.columns)})")

    for col in ["지출", "노출", "링크클릭", "예약"]:
        work_df[col] = _to_clean_int_series(work_df[col])

    work_df["계산_CTR(%)"] = (
        work_df["링크클릭"] / work_df["노출"].replace(0, pd.NA) * 100
    ).fillna(0.0).round(2)

    summary_by_variant = {}
    for variant in ["A", "B"]:
        sub = work_df[work_df["시안"] == variant]
        spend = int(sub["지출"].sum())
        impressions = int(sub["노출"].sum())
        clicks = int(sub["링크클릭"].sum())
        bookings = int(sub["예약"].sum())

        ctr = round((clicks / impressions) * 100, 2) if impressions > 0 else 0.0
        cpc = round(spend / clicks) if clicks > 0 else 0
        cpa = round(spend / bookings) if bookings > 0 else 0

        summary_by_variant[variant] = {
            "시안": variant,
            "컨셉": concepts.get(variant, f"시안 {variant}"),
            "지출": spend,
            "노출": impressions,
            "링크클릭": clicks,
            "CTR(%)": ctr,
            "CPC(원)": cpc,
            "예약(건)": bookings,
            "예약당비용(원)": cpa
        }

    total_ad_bookings = summary_by_variant["A"]["예약(건)"] + summary_by_variant["B"]["예약(건)"]
    final_booked_rooms = existing_booked_rooms + total_ad_bookings
    occupancy_pct = round((final_booked_rooms / total_weekday_rooms) * 100)
    exact_occupancy_pct = round((final_booked_rooms / total_weekday_rooms) * 100, 1)

    target_rooms_needed = int((total_weekday_rooms * (target_occupancy_pct / 100)) + 0.9999)
    shortfall_rooms = max(0, target_rooms_needed - final_booked_rooms)

    # 예약 건수 우선, 동률 시 CTR 우선으로 실제 승자 판정
    a_stat = summary_by_variant["A"]
    b_stat = summary_by_variant["B"]
    if (b_stat["예약(건)"], b_stat["CTR(%)"]) >= (a_stat["예약(건)"], a_stat["CTR(%)"]):
        winner = "B"
    else:
        winner = "A"

    return {
        "raw_df": work_df,
        "variants": summary_by_variant,
        "total_ad_bookings": total_ad_bookings,
        "final_booked_rooms": final_booked_rooms,
        "total_weekday_rooms": total_weekday_rooms,
        "occupancy_pct": occupancy_pct,
        "exact_occupancy_pct": exact_occupancy_pct,
        "target_occupancy_pct": target_occupancy_pct,
        "shortfall_rooms": shortfall_rooms,
        "winner": winner
    }


def generate_second_round_plan(analysis_result: Dict) -> Dict:
    """하드코딩 없이 실제 승자·패자 수치로부터 2차 학습 지침을 동적 생성"""
    win_key = analysis_result["winner"]
    lose_key = "A" if win_key == "B" else "B"
    win_data = analysis_result["variants"][win_key]
    lose_data = analysis_result["variants"][lose_key]

    ctr_ratio = round(win_data["CTR(%)"] / lose_data["CTR(%)"], 2) if lose_data["CTR(%)"] > 0 else 1.0
    booking_diff = win_data["예약(건)"] - lose_data["예약(건)"]

    return {
        "learning_note": (
            f"[실제 성과 학습] 시안 {win_key}({win_data['컨셉']})가 CTR {win_data['CTR(%)']}% "
            f"(시안 {lose_key} {lose_data['CTR(%)']}% 대비 {ctr_ratio}배), 예약 {win_data['예약(건)']}건(+{booking_diff}건), "
            f"예약당 비용 {win_data['예약당비용(원)']:,}원으로 우위를 기록함."
        ),
        "shifted_core_message": f"'{win_data['컨셉']}' 핵심 소구를 메인으로 확장하고, '{lose_data['컨셉']}'은 보조 요소로 재배치",
        "next_action_plan": [
            f"데이터 판정: 열세였던 시안 {lose_key}({lose_data['컨셉']}) 단독 소구를 축소하고, 검증된 시안 {win_key}({win_data['컨셉']}) 중심으로 2차 A/B 시안 재설계",
            f"목표 가동률({analysis_result['target_occupancy_pct']}%) 달성에 부족한 잔여 {analysis_result['shortfall_rooms']}실 확보를 위해 승리 컨셉의 세부 변형(디테일 컷 vs 공간/혜택 결합 컷) 비교 테스트 진행",
            f"예산 50만 원을 승리 시안 효율(CPA {win_data['예약당비용(원)']:,}원) 기준으로 집중 집행하여 목표 가동률 돌파 추진"
        ]
    }