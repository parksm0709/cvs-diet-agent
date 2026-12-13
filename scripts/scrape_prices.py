"""CU, GS25, 이마트24 공식 홈페이지에서 상품명과 가격을 수집해 data/cvs_prices.csv로 저장한다.

사용법:
  python scripts/scrape_prices.py
"""
import re
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
TODAY = date.today().isoformat()


def parse_price(text: str) -> int | None:
    digits = re.sub(r"[^0-9]", "", str(text))
    return int(digits) if digits else None


def scrape_cu(max_pages: int = 3) -> list[dict]:
    rows = []
    categories = [
        ("10", "간편식사"),
        ("20", "즉석조리"),
        ("30", "과자류"),
        ("50", "식품"),
        ("60", "음료"),
    ]
    for code, cat_name in categories:
        for page in range(1, max_pages + 1):
            time.sleep(1)
            r = requests.post(
                "https://cu.bgfretail.com/product/productAjax.do",
                headers=HEADERS,
                data={"pageIndex": page, "listType": 1, "searchMainCategory": code, "searchSubCategory": ""},
                timeout=10,
            )
            r.raise_for_status()
            items = BeautifulSoup(r.text, "html.parser").select("li.prod_list")
            if not items:
                break
            for item in items:
                name_el = item.select_one(".name")
                price_el = item.select_one(".price")
                if not name_el or not price_el:
                    continue
                price = parse_price(price_el.get_text(strip=True))
                if price is not None:
                    rows.append({"상품명": name_el.get_text(strip=True), "가격": price, "편의점": "CU", "분류": cat_name, "수집일": TODAY})

    for page in range(1, max_pages + 1):
        time.sleep(1)
        r = requests.post(
            "https://cu.bgfretail.com/event/plusAjax.do",
            headers=HEADERS,
            data={"pageIndex": page, "listType": 1, "searchCondition": ""},
            timeout=10,
        )
        r.raise_for_status()
        items = BeautifulSoup(r.text, "html.parser").select("li.prod_list")
        if not items:
            break
        for item in items:
            name_el = item.select_one(".name")
            price_el = item.select_one(".price")
            if not name_el or not price_el:
                continue
            price = parse_price(price_el.get_text(strip=True))
            if price is not None:
                rows.append({"상품명": name_el.get_text(strip=True), "가격": price, "편의점": "CU", "분류": "행사상품", "수집일": TODAY})
    return rows


def scrape_emart24(max_pages: int = 3) -> list[dict]:
    rows = []
    endpoints = [
        ("https://www.emart24.co.kr/goods/ff", "간편식사"),
        ("https://www.emart24.co.kr/goods/event", "행사상품"),
    ]
    for url, cat_name in endpoints:
        for page in range(1, max_pages + 1):
            time.sleep(1)
            r = requests.get(url, params={"page": page}, headers=HEADERS, timeout=10)
            r.raise_for_status()
            items = BeautifulSoup(r.text, "html.parser").select(".itemWrap")
            if not items:
                break
            for item in items:
                name_el = item.select_one(".itemtitle")
                price_el = item.select_one(".price")
                if not name_el or not price_el:
                    continue
                price = parse_price(price_el.get_text(strip=True))
                if price is not None:
                    rows.append({"상품명": name_el.get_text(strip=True), "가격": price, "편의점": "이마트24", "분류": cat_name, "수집일": TODAY})
    return rows


def scrape_gs25() -> list[dict]:
    time.sleep(1)
    r = requests.get("https://gs25.gsretail.com/gscvs/ko/products/youus-freshfood", headers=HEADERS, timeout=10)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    items = soup.select(".prod_box")
    if not items:
        raise RuntimeError("GS25는 SPA(클라이언트 렌더링) 페이지라 정적 HTML에서 상품 목록을 찾을 수 없습니다.")
    return []


def main():
    all_rows = []
    for name, fn in [("CU", scrape_cu), ("GS25", scrape_gs25), ("이마트24", scrape_emart24)]:
        try:
            rows = fn()
            print(f"{name}: {len(rows)}개 수집")
            all_rows.extend(rows)
        except Exception as e:
            print(f"{name}: 수집 실패 ({e})")

    df = pd.DataFrame(all_rows, columns=["상품명", "가격", "편의점", "분류", "수집일"])
    df = df.drop_duplicates(subset=["상품명"])
    dst = Path(__file__).resolve().parent.parent / "data" / "cvs_prices.csv"
    df.to_csv(dst, index=False, encoding="utf-8-sig")
    print(f"중복 제거 후 총 {len(df)}개 저장 → {dst}")


if __name__ == "__main__":
    main()
