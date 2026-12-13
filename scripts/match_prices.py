"""실제 편의점 가격(CU·이마트24 홈페이지 수집 가격 등)을 영양성분 후보에 붙인다.

사용법:
  python scripts/match_prices.py 가격원본.csv
입력:
  data/foods_candidates.csv  (make_foods.py 결과: 영양성분)
  가격원본.csv               (상품명·가격 열이 있는 CSV, 예: data/cvs_prices.csv)
결과:
  data/foods.csv             가격을 찾은 품목만 (앱이 읽는 파일)
  data/price_match_report.csv 매칭 결과 전체 (검토용)

매칭 방법:
  1) 상품명을 정규화(공백·괄호·특수문자 제거, 소문자)해서 완전히 같으면 '정확' 매칭
  2) 아니면 difflib 유사도가 기준(기본 0.88) 이상인 가장 비슷한 상품을 '유사' 매칭
  가격은 같은 상품의 여러 점포·월 기록 중 중앙값을 쓴다.
"""
import argparse
import difflib
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NAME_COLS = ["상품명", "품목명", "제품명"]
PRICE_COLS = ["가격", "판매가", "판매가격", "소비자가격", "단가", "평균판매가격"]
SPEC_COLS = ["규격", "용량", "용량규격"]


def read_csv_any(path):
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없습니다: {path}")


def pick(df, candidates, what):
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:                      # 부분 일치(예: '판매가격(원)')
        if any(k in str(c) for k in candidates):
            return c
    raise KeyError(f"{what} 열을 찾지 못했습니다. 실제 열 이름: {list(df.columns)}")


PREFIX = re.compile(r"^\s*[가-힣a-zA-Z]{1,3}\)\s*")   # CU식 분류 표시: '샐)', '김)', '도)' 등


def norm(name: str) -> str:
    s = PREFIX.sub("", str(name)).lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)            # 괄호 안 내용 제거
    s = re.sub(r"\d+(\.\d+)?(g|ml|l|kg|입|개)", "", s)  # 용량·개수 표시 제거
    s = re.sub(r"[^0-9a-z가-힣]", "", s)               # 공백·특수문자 제거
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("price_csv")
    ap.add_argument("--cutoff", type=float, default=0.85, help="유사 매칭 기준(0~1)")
    ap.add_argument("--source", default="CU·이마트24 공식 홈페이지 상품 정보(2026-12-13 수집)")
    a = ap.parse_args()

    foods = read_csv_any(ROOT / "data" / "foods_candidates.csv")
    raw = read_csv_any(a.price_csv)
    name_c = pick(raw, NAME_COLS, "상품명")
    price_c = pick(raw, PRICE_COLS, "가격")
    spec_c = next((c for c in SPEC_COLS if c in raw.columns), None)
    print(f"가격 원본 {len(raw):,}행 · 상품명 열 '{name_c}' · 가격 열 '{price_c}'")

    raw["_가격"] = pd.to_numeric(raw[price_c].astype(str).str.replace(",", ""), errors="coerce")
    raw = raw[(raw["_가격"] >= 300) & (raw["_가격"] <= 30000)]
    raw["_키"] = raw[name_c].map(norm)
    raw = raw[raw["_키"].str.len() >= 2]
    agg = raw.groupby("_키").agg(가격=("_가격", "median"), 가격_상품명=(name_c, "first"),
                                기록수=("_가격", "size"))
    if spec_c:
        agg["가격_규격"] = raw.groupby("_키")[spec_c].first()
    print(f"가격이 있는 상품(중복 제거) {len(agg):,}개")

    keys = list(agg.index)
    by_first = defaultdict(list)                          # 첫 글자별로 묶어 비교 속도 향상
    for k in keys:
        by_first[k[0]].append(k)

    rows = []
    for _, f in foods.iterrows():
        k = norm(f["식품명"])
        method, score, hit = "", 0.0, None
        if k in agg.index:
            method, score, hit = "정확", 1.0, k
        elif len(k) >= 2:
            close = difflib.get_close_matches(k, by_first.get(k[0], []), n=1, cutoff=a.cutoff)
            if close:
                hit = close[0]
                method, score = "유사", round(difflib.SequenceMatcher(None, k, hit).ratio(), 3)
            elif len(k) >= 5:
                # 편의점 상품명은 끝이 잘려 있으므로(예: '오리지널닭가슴살샐러') 포함 관계도 확인
                subs = [p for p in keys if len(p) >= 5 and (p in k or k in p)]
                if subs:
                    hit = max(subs, key=len)
                    score = round(difflib.SequenceMatcher(None, k, hit).ratio(), 3)
                    if score >= 0.6:
                        method = "포함"
                    else:
                        hit = None
        rec = f.to_dict()
        if hit:
            rec.update({"가격": int(round(agg.loc[hit, "가격"] / 10) * 10),
                        "가격_상품명": agg.loc[hit, "가격_상품명"],
                        "가격_규격": agg.loc[hit].get("가격_규격", ""),
                        "가격_기록수": int(agg.loc[hit, "기록수"]),
                        "매칭": method, "유사도": score,
                        "가격출처": a.source})
        else:
            rec.update({"가격": None, "매칭": "없음", "유사도": 0.0})
        rows.append(rec)

    rep = pd.DataFrame(rows)
    rep.to_csv(ROOT / "data" / "price_match_report.csv", index=False, encoding="utf-8-sig")
    ok = rep[rep["매칭"] != "없음"].copy()
    ok["가격"] = ok["가격"].astype(int)
    # 1회분이 아닌 업소용·대용량·원재료와 비정상 값 제거 (한 번에 먹는 편의점 식품만 남김)
    bulk = r"B2B|업소|kg|KG|대용량|벌크|원료|급식|김밥용|\d{4,}g|박스|세트|선물"
    before = len(ok)
    ok = ok[ok["열량"].between(40, 1200) & (ok["단백질"] <= 80) & (ok["나트륨"] <= 3000)
            & ~ok["식품명"].astype(str).str.contains(bulk, na=False)]
    ok = ok.drop_duplicates("식품명")
    print(f"1회분이 아닌 품목·비정상 값·중복 {before - len(ok)}개 제외")
    keep = ["식품명", "카테고리", "가격", "열량", "단백질", "지방", "탄수화물", "당류", "나트륨",
            "유제품", "매운맛", "육류", "매칭", "유사도", "가격_상품명", "가격_규격", "가격출처"]
    keep = [c for c in keep if c in ok.columns]
    ok[keep].to_csv(ROOT / "data" / "foods.csv", index=False, encoding="utf-8-sig")

    print(f"\n가격을 찾은 품목: {len(ok):,}개 (정확 {int((ok['매칭'] == '정확').sum())}, 유사 {int((ok['매칭'] == '유사').sum())}, 포함 {int((ok['매칭'] == '포함').sum())})")
    print(ok["카테고리"].value_counts().to_string())
    print("\n→ data/foods.csv 저장. '유사'·'포함' 매칭은 가격_상품명과 식품명이 같은 상품인지 확인하세요.")
    print("→ 전체 결과: data/price_match_report.csv")


if __name__ == "__main__":
    main()
