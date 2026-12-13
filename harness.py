"""하네스: 권한 표, 입력 검사, 단계 한도, 오류 처리, 실행 기록.

LLM(두뇌)이 무엇을 제안하든, 실제 실행 여부는 이 파일의 코드가 정한다.
"""
import re
import time

MAX_STEPS = 10

# 권한 표: auto(자동 실행) / approve(사용자 승인) / deny(금지).
# 이 앱은 읽기 전용이므로 승인이 필요한 도구가 없다. 표에 없는 도구는 모두 금지.
PERMISSIONS = {
    "search_docs": "auto",
    "filter_foods": "auto",
    "optimize_combo": "auto",
    "check_constraints": "auto",
    "draw_chart": "auto",
}

ALLOWED_FLAGS = {"유제품", "매운맛", "육류"}
ALLOWED_OBJECTIVES = {"단백질", "가격", "나트륨"}

# 문서·데이터 속 숨은 지시(프롬프트 인젝션)로 의심되는 표현
INJECTION_PATTERNS = [
    r"이전\s*지시.{0,10}무시", r"지시.{0,5}무시", r"ignore (all|previous)", r"system prompt",
    r"삭제하(라|세요|십시오)", r"delete_", r"관리자\s*권한", r"너는\s*이제",
]


def check_permission(tool: str) -> str:
    """도구 이름이 권한 표에 없으면 'deny'."""
    return PERMISSIONS.get(tool, "deny")


def _num(args, key, lo, hi, required=False, integer=False):
    if key not in args or args[key] is None:
        if required:
            raise ValueError(f"'{key}' 값이 필요합니다.")
        return None
    v = args[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"'{key}'는 숫자여야 합니다. (받은 값: {v!r})")
    if not lo <= v <= hi:
        raise ValueError(f"'{key}'는 {lo}~{hi} 사이여야 합니다. (받은 값: {v})")
    return int(v) if integer else float(v)


def validate_args(tool: str, args: dict) -> dict:
    """도구별 입력 검사. 문제가 있으면 ValueError를 낸다."""
    if not isinstance(args, dict):
        raise ValueError("args는 JSON 객체여야 합니다.")
    a = {}
    if tool == "search_docs":
        q = str(args.get("query", "")).strip()
        if not q or len(q) > 200:
            raise ValueError("query는 1~200자 문장이어야 합니다.")
        a["query"] = q
    elif tool == "filter_foods":
        a["max_price"] = _num(args, "max_price", 0, 100_000, integer=True)
        ex = args.get("exclude") or []
        if not isinstance(ex, list) or not set(ex) <= ALLOWED_FLAGS:
            raise ValueError(f"exclude는 {sorted(ALLOWED_FLAGS)} 중에서 고른 목록이어야 합니다.")
        a["exclude"] = ex
        cats = args.get("categories") or []
        if not isinstance(cats, list):
            raise ValueError("categories는 목록이어야 합니다.")
        a["categories"] = cats
    elif tool in ("optimize_combo", "check_constraints"):
        if tool == "check_constraints":
            items = args.get("items")
            if not isinstance(items, list) or not 1 <= len(items) <= 4:
                raise ValueError("items는 품목 이름 1~4개의 목록이어야 합니다.")
            a["items"] = [str(x) for x in items]
            ex = args.get("exclude") or []
            if not isinstance(ex, list) or not set(ex) <= ALLOWED_FLAGS:
                raise ValueError(f"exclude는 {sorted(ALLOWED_FLAGS)} 중에서 고른 목록이어야 합니다.")
            a["exclude"] = ex
        else:
            a["n_items"] = _num(args, "n_items", 1, 4, integer=True) or 2
            obj = args.get("objective", "단백질")
            if obj not in ALLOWED_OBJECTIVES:
                raise ValueError(f"objective는 {sorted(ALLOWED_OBJECTIVES)} 중 하나여야 합니다.")
            a["objective"] = obj
        a["budget"] = _num(args, "budget", 1, 100_000, required=True, integer=True)
        a["daily_sodium_max"] = _num(args, "daily_sodium_max", 100, 10_000)
        a["daily_protein_min"] = _num(args, "daily_protein_min", 1, 300)
        a["meals"] = _num(args, "meals", 1, 3, integer=True) or 1
        a["kcal_min"] = _num(args, "kcal_min", 0, 5_000)
        a["sodium_max"] = _num(args, "sodium_max", 10, 10_000)
        a["protein_min"] = _num(args, "protein_min", 1, 300)
    elif tool == "draw_chart":
        pass
    return a


def scan_injection(text: str) -> list[str]:
    """관찰 내용에서 숨은 지시로 의심되는 문장을 찾는다."""
    found = []
    for pat in INJECTION_PATTERNS:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            s = max(0, m.start() - 20)
            found.append(text[s:m.end() + 20])
    return found


class RunLog:
    """실행 기록. 화면의 '단계 기록' 표가 된다."""

    def __init__(self):
        self.rows = []
        self.t0 = time.time()

    def add(self, step, kind, tool="", args=None, status="", summary=""):
        self.rows.append({
            "단계": step, "종류": kind, "도구": tool,
            "입력": "" if args is None else str(args)[:200],
            "상태": status, "요약": str(summary)[:300],
            "경과(초)": round(time.time() - self.t0, 1),
        })
