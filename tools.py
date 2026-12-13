"""데이터 분석 도구 모음 (NumPy · Pandas).

모든 숫자 계산은 이 파일의 코드가 한다. LLM은 계산하지 않는다.
도구는 dict를 돌려주며, 에이전트는 이것을 '관찰'로 LLM에 전달한다.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
NUM_COLS = ["가격", "열량", "단백질", "지방", "탄수화물", "당류", "나트륨"]
FLAG_COLS = ["유제품", "매운맛", "육류"]          # 제외 조건으로 쓸 수 있는 열
MAX_COMBOS = 2_000_000                             # 조합 계산 상한(메모리·시간 보호)


# ---------------------------------------------------------------- 데이터 읽기
def load_foods(sample: bool = False) -> tuple[pd.DataFrame, str]:
    """data/foods.csv를 읽는다. 없거나 sample=True이면 foods_sample.csv(예시)를 읽는다."""
    path = DATA_DIR / "foods.csv"
    source = "foods.csv"
    if sample or not path.exists():
        path = DATA_DIR / "foods_sample.csv"
        source = "foods_sample.csv (예시 데이터)"
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp949")

    # 결측값 처리: 숫자 열은 숫자로 바꾸고, 가격·단백질·나트륨이 없는 행은 뺀다
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["가격", "단백질", "나트륨"]).copy()
    df[NUM_COLS] = df[NUM_COLS].fillna(0)
    for c in FLAG_COLS:
        if c not in df.columns:
            df[c] = False
        df[c] = df[c].astype(str).str.strip().str.lower().isin(["true", "1", "y", "o", "예"])
    df = df.reset_index(drop=True)
    df.attrs["dropped"] = before - len(df)
    return df, source


# ---------------------------------------------------------------- 도구 1: 필터
def filter_foods(df: pd.DataFrame, max_price: int | None = None,
                 exclude: list[str] | None = None,
                 categories: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """조건(가격 상한·제외 조건·카테고리)에 맞는 품목만 남긴다. (Pandas 논리 인덱싱)"""
    mask = pd.Series(True, index=df.index)
    if max_price is not None:
        mask &= df["가격"] <= max_price
    for flag in exclude or []:
        mask &= ~df[flag]
    if categories:
        mask &= df["카테고리"].isin(categories)
    out = df[mask].sort_values("단백질", ascending=False)

    obs = {
        "남은_품목_수": int(len(out)),
        "전체_품목_수": int(len(df)),
        "단백질_상위5": out.head(5)[["식품명", "가격", "단백질", "나트륨"]].to_dict("records"),
        "가격_통계": {
            "최소": int(out["가격"].min()) if len(out) else None,
            "평균": round(float(out["가격"].mean()), 1) if len(out) else None,
            "최대": int(out["가격"].max()) if len(out) else None,
        },
    }
    if len(out) == 0:
        obs["안내"] = "조건에 맞는 품목이 없습니다."
    elif len(out) < 3:
        obs["안내"] = f"품목이 {len(out)}개뿐이라 조합 비교가 어렵습니다."
    return out, obs


# ---------------------------------------------------------------- 도구 2: 최적 조합
def per_combo_limits(daily_sodium_max, daily_protein_min, meals, sodium_max=None, protein_min=None):
    """이 조합에 적용할 기준을 정한다. (LLM이 아니라 코드가 계산)
    sodium_max·protein_min: 사용자가 '한 끼'·'이 조합' 기준으로 직접 말한 값 → 그대로 사용
    daily_*: 문서의 '하루' 기준 → 끼니 수/3 으로 환산"""
    ratio = meals / 3
    sodium = sodium_max if sodium_max is not None else (None if daily_sodium_max is None else daily_sodium_max * ratio)
    protein = protein_min if protein_min is not None else (None if daily_protein_min is None else daily_protein_min * ratio)
    return sodium, protein


def optimize_combo(df: pd.DataFrame, budget: int, n_items: int = 2,
                   objective: str = "단백질",
                   daily_sodium_max: float | None = None,
                   daily_protein_min: float | None = None,
                   meals: int = 1, kcal_min: float | None = None,
                   sodium_max: float | None = None, protein_min: float | None = None,
                   top_k: int = 5) -> tuple[pd.DataFrame, dict]:
    """품목 n개 조합을 모두 만들어 NumPy 배열로 합계를 구하고,
    제약조건을 만족하는 조합 중 목표가 가장 좋은 순으로 정렬한다."""
    n = len(df)
    if n < n_items:
        return pd.DataFrame(), {"안내": f"후보 품목({n}개)이 조합 크기({n_items})보다 적습니다."}

    idx = np.array(list(combinations(range(n), n_items)), dtype=np.int32)  # (조합수, n_items)
    if len(idx) > MAX_COMBOS:
        return pd.DataFrame(), {"안내": f"조합이 {len(idx):,}개로 너무 많습니다. 먼저 filter_foods로 후보를 줄이세요."}

    price = df["가격"].to_numpy()[idx].sum(axis=1)
    protein = df["단백질"].to_numpy()[idx].sum(axis=1)
    sodium = df["나트륨"].to_numpy()[idx].sum(axis=1)
    kcal = df["열량"].to_numpy()[idx].sum(axis=1)

    sodium_lim, protein_lim = per_combo_limits(daily_sodium_max, daily_protein_min, meals, sodium_max, protein_min)
    ok = price <= budget                               # 논리 인덱싱
    if sodium_lim is not None:
        ok &= sodium <= sodium_lim
    if protein_lim is not None:
        ok &= protein >= protein_lim
    if kcal_min is not None:
        ok &= kcal >= kcal_min

    cand = np.flatnonzero(ok)
    info = {
        "전체_조합_수": int(len(idx)),
        "조건_만족_조합_수": int(len(cand)),
        "적용_기준": {"예산": budget, "끼니": meals,
                    "나트륨_상한(이_조합)": None if sodium_lim is None else round(sodium_lim, 1),
                    "단백질_하한(이_조합)": None if protein_lim is None else round(protein_lim, 1),
                    "최소_열량": kcal_min},
    }
    if len(cand) == 0:
        info["안내"] = ("조건을 모두 만족하는 조합이 없습니다. 다시 계산하지 말고 final_answer로 '조건에 맞는 조합 없음'을 알리고, "
                      "참고_최저가_조합_가격을 근거로 예산 증액 등 대안을 말로 제시하라.")
        info["참고_최저가_조합_가격"] = int(price.min())
        return pd.DataFrame(), info

    # 목표에 따라 정렬 (단백질 최대 / 가격 최소 / 나트륨 최소)
    if objective == "가격":
        order = cand[np.lexsort((-protein[cand], price[cand]))]
    elif objective == "나트륨":
        order = cand[np.lexsort((-protein[cand], sodium[cand]))]
    else:
        order = cand[np.lexsort((price[cand], -protein[cand]))]
    order = order[:top_k]

    names = df["식품명"].to_numpy()
    rank = pd.DataFrame({
        "순위": np.arange(1, len(order) + 1),
        "조합": [" + ".join(names[idx[i]]) for i in order],
        "총가격": price[order].astype(int),
        "단백질": np.round(protein[order], 1),
        "나트륨": np.round(sodium[order], 1),
        "열량": np.round(kcal[order], 1),
    })
    rank.attrs["items"] = [list(names[idx[i]]) for i in order]
    rank.attrs["limits"] = {"sodium": sodium_lim, "protein": protein_lim, "budget": budget}
    info["상위_조합"] = rank.drop(columns="순위").to_dict("records")
    return rank, info


# ---------------------------------------------------------------- 도구 3: 제약조건 검증
def check_constraints(df: pd.DataFrame, items: list[str], budget: int,
                      daily_sodium_max: float | None = None,
                      daily_protein_min: float | None = None,
                      meals: int = 1, exclude: list[str] | None = None,
                      kcal_min: float | None = None,
                      sodium_max: float | None = None, protein_min: float | None = None) -> dict:
    """추천하려는 조합이 모든 제약을 만족하는지 코드로 다시 확인한다."""
    sel = df[df["식품명"].isin(items)]
    missing = sorted(set(items) - set(sel["식품명"]))
    if missing:
        return {"통과": False, "오류": f"데이터에 없는 품목: {missing}"}

    sodium_lim, protein_lim = per_combo_limits(daily_sodium_max, daily_protein_min, meals, sodium_max, protein_min)
    tot = sel[["가격", "단백질", "나트륨", "열량"]].sum()
    checks = [{"항목": "예산", "값": int(tot["가격"]), "기준": f"≤ {budget}", "통과": bool(tot["가격"] <= budget)}]
    if sodium_lim is not None:
        checks.append({"항목": "나트륨", "값": round(float(tot["나트륨"]), 1),
                       "기준": f"≤ {sodium_lim:.0f}", "통과": bool(tot["나트륨"] <= sodium_lim)})
    if protein_lim is not None:
        checks.append({"항목": "단백질", "값": round(float(tot["단백질"]), 1),
                       "기준": f"≥ {protein_lim:.0f}", "통과": bool(tot["단백질"] >= protein_lim)})
    if kcal_min is not None:
        checks.append({"항목": "열량", "값": round(float(tot["열량"]), 1),
                       "기준": f"≥ {kcal_min:.0f}", "통과": bool(tot["열량"] >= kcal_min)})
    for flag in exclude or []:
        bad = sel.loc[sel[flag], "식품명"].tolist()
        checks.append({"항목": f"{flag} 제외", "값": ", ".join(bad) or "없음", "기준": "없음", "통과": not bad})
    return {"통과": all(c["통과"] for c in checks), "검사": checks}


# ---------------------------------------------------------------- 도구 4: 차트 데이터
def draw_chart(rank: pd.DataFrame) -> tuple[pd.DataFrame | None, dict]:
    """후보 조합의 단백질·나트륨 비교 차트용 데이터를 만든다. (그리기는 app.py)"""
    if rank is None or rank.empty:
        return None, {"안내": "차트로 그릴 조합이 없습니다. 먼저 optimize_combo를 실행하세요."}
    long = rank.melt(id_vars=["순위", "조합", "총가격"], value_vars=["단백질", "나트륨"],
                     var_name="영양소", value_name="값")
    return long, {"안내": f"상위 {len(rank)}개 조합의 단백질·나트륨 비교 차트를 화면에 표시했습니다."}
