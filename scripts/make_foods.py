"""식약처 '전국통합식품영양성분정보(가공식품)' CSV에서 편의점 품목 후보를 뽑는다.

사용법:
  python scripts/make_foods.py 원본.csv
결과:
  data/foods_candidates.csv  ← 여기서 쓸 품목만 남기고, 가격·카테고리·제외조건 열을 채운 뒤
                                data/foods.csv 로 저장한다.

영양성분은 '영양성분함량기준량'(예: 100g) 기준이므로 '식품중량'(예: 120g)에 맞춰 1개 기준으로 환산한다.
"""
import re
import sys
from pathlib import Path

import pandas as pd

KEYWORDS = ["삼각김밥", "김밥", "도시락", "샌드위치", "샐러드", "닭가슴살", "계란", "구운란", "반숙란",
            "두부", "프로틴", "단백질", "요거트", "두유", "우유", "컵라면", "소시지", "고구마", "주먹밥"]

COLS = {"에너지(kcal)": "열량", "단백질(g)": "단백질", "지방(g)": "지방", "탄수화물(g)": "탄수화물",
        "당류(g)": "당류", "나트륨(mg)": "나트륨"}


CVS_COMPANIES = ["GS리테일", "지에스리테일", "BGF리테일", "비지에프리테일", "코리아세븐", "세븐일레븐", "이마트24"]

CATEGORY_RULES = [
    (["삼각김밥", "김밥", "주먹밥"], "김밥류"),
    (["도시락"], "도시락"),
    (["샌드위치"], "샌드위치"),
    (["샐러드"], "샐러드"),
    (["닭가슴살", "계란", "구운란", "반숙란", "두부"], "단백질식품"),
    (["우유", "두유", "단백질음료", "프로틴음료"], "음료"),
    (["컵라면"], "면류"),
]


def classify_category(name: str) -> str:
    for kws, cat in CATEGORY_RULES:
        if any(k in name for k in kws):
            return cat
    return "간식"


def has_any(series: pd.Series, kws: list[str]) -> pd.Series:
    return series.astype(str).str.contains("|".join(kws), na=False)


def grams(s):
    m = re.search(r"([\d.]+)\s*(g|ml|mL)", str(s))
    return float(m.group(1)) if m else None


def main(src):
    try:
        raw = pd.read_csv(src, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        raw = pd.read_csv(src, encoding="cp949", low_memory=False)

    cvs_pat = "|".join(CVS_COMPANIES)
    dist_col = raw.get("유통업체명", pd.Series("", index=raw.index)).astype(str)
    mfg_col = raw.get("제조사명", pd.Series("", index=raw.index)).astype(str)
    is_cvs = dist_col.str.contains(cvs_pat, na=False) | mfg_col.str.contains(cvs_pat, na=False)

    kw_pat = "|".join(KEYWORDS)
    is_kw = raw["식품명"].astype(str).str.contains(kw_pat, na=False)

    mask = is_cvs | is_kw
    df = raw[mask].copy()
    df_is_cvs = is_cvs[mask]

    base = df["영양성분함량기준량"].map(grams)
    weight = df["식품중량"].map(grams)
    factor = (weight / base).where(base.notna() & weight.notna(), 1.0)

    names = df["식품명"].astype(str)
    out = pd.DataFrame({
        "식품명": df["식품명"],
        "유통업체명": df.get("유통업체명", ""),
        "제조사명": df.get("제조사명", ""),
        "편의점PB": df_is_cvs.values,
        "카테고리": names.map(classify_category),
        "가격": "",
    })
    for k, v in COLS.items():
        out[v] = (pd.to_numeric(df[k], errors="coerce") * factor).round(1)
    known = base.notna() & weight.notna()
    out["환산여부"] = known.map({True: "1개 기준", False: "기준량 그대로(포장 표시로 확인 필요)"})
    out["유제품"] = has_any(names, ["우유", "요거트", "치즈", "라떼"])
    out["매운맛"] = has_any(names, ["매운", "불닭", "떡볶이", "김치"])
    out["육류"] = has_any(names, ["닭", "돼지", "소고기", "햄", "소시지", "불고기", "제육"])
    out = out.dropna(subset=["단백질", "나트륨"]).drop_duplicates("식품명")

    out["_is_1unit"] = out["환산여부"] == "1개 기준"
    out = out.sort_values(by=["편의점PB", "_is_1unit"], ascending=[False, False]).drop(columns=["_is_1unit"])

    dst = Path(__file__).resolve().parent.parent / "data" / "foods_candidates.csv"
    out.to_csv(dst, index=False, encoding="utf-8-sig")
    print(f"후보 {len(out)}개 (편의점PB {int(out['편의점PB'].sum())}개) → {dst}")
    print("카테고리별 개수:")
    print(out["카테고리"].value_counts().to_string())
    print("엑셀로 열어 30~40개만 남기고 가격·카테고리·제외조건(True/False)을 채운 뒤 data/foods.csv로 저장하세요.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("사용법: python scripts/make_foods.py 원본.csv")
    main(sys.argv[1])
