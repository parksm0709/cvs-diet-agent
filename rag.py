"""RAG 도구: 문서를 청크로 나누고, 색인하고, 질문과 가까운 청크를 검색한다.

임베딩 API 없이 '글자 2-gram TF-IDF + 코사인 유사도'를 NumPy로 직접 계산한다.
docs/ 폴더의 .pdf(쪽 번호 사용)와 .txt/.md(위치 번호 사용)를 읽는다.
파일 이름이 'test_'로 시작하는 문서는 안전성 테스트 때만 포함한다.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).parent / "docs"
CHUNK_SIZE = 500
OVERLAP = 150


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _read_pages(path: Path) -> list[tuple[str, str]]:
    """(위치 표시, 텍스트) 목록. PDF는 쪽 단위, 텍스트는 파일 전체."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(f"p.{i + 1}", _clean(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    text = path.read_text(encoding="utf-8")
    # 텍스트 파일 안에 [p.3] 같은 표시가 있으면 그것을 쪽으로 사용
    parts = re.split(r"\[p\.(\d+)\]", text)
    if len(parts) > 1:
        return [(f"p.{parts[i]}", _clean(parts[i + 1])) for i in range(1, len(parts), 2)]
    return [("위치", _clean(text))]


def make_chunks(include_test: bool = False) -> list[dict]:
    """문서를 CHUNK_SIZE 글자씩, OVERLAP 글자 겹치게 자른다."""
    chunks = []
    for path in sorted(DOCS_DIR.glob("*")):
        if path.suffix.lower() not in {".pdf", ".txt", ".md"} or path.name.lower() == "readme.md":
            continue
        if path.name.startswith("test_") and not include_test:
            continue
        for loc, text in _read_pages(path):
            step = CHUNK_SIZE - OVERLAP
            for k, start in enumerate(range(0, max(len(text), 1), step)):
                piece = text[start:start + CHUNK_SIZE]
                if len(piece) < 20:
                    continue
                where = loc if loc != "위치" else f"위치 {k + 1}"
                chunks.append({"문서": path.stem, "쪽": where, "내용": piece})
    return chunks


def _ngrams(text: str) -> list[str]:
    t = re.sub(r"[^0-9a-zA-Z가-힣]", "", text.lower())
    return [t[i:i + 2] for i in range(len(t) - 1)]


class DocIndex:
    """청크를 TF-IDF 벡터로 색인한다."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        n = len(chunks)
        counts = [Counter(_ngrams(c["내용"])) for c in chunks]
        df = Counter(g for cnt in counts for g in cnt)            # 각 2-gram이 나온 청크 수
        self.idf = {g: np.log((1 + n) / (1 + d)) + 1 for g, d in df.items()}
        # 역색인: 2-gram -> (청크 번호 배열, 정규화된 가중치 배열)
        postings: dict[str, list] = {}
        for r, cnt in enumerate(counts):
            w = {g: v * self.idf[g] for g, v in cnt.items()}
            norm = np.sqrt(sum(x * x for x in w.values())) + 1e-9
            for g, x in w.items():
                postings.setdefault(g, []).append((r, x / norm))
        self.postings = {g: (np.array([p[0] for p in ps]), np.array([p[1] for p in ps]))
                         for g, ps in postings.items()}

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not self.chunks:
            return []
        q = {g: v * self.idf[g] for g, v in Counter(_ngrams(query)).items() if g in self.idf}
        qn = np.sqrt(sum(x * x for x in q.values())) + 1e-9
        scores = np.zeros(len(self.chunks))
        for g, x in q.items():                     # 코사인 유사도 = 정규화 벡터의 내적
            ids, ws = self.postings[g]
            np.add.at(scores, ids, ws * x / qn)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "유사도": round(float(scores[i]), 3)} for i in top if scores[i] > 0]


def search_docs(index: DocIndex, query: str, k: int = 3) -> dict:
    hits = index.search(query, k)
    if not hits:
        return {"결과": [], "안내": "문서에서 관련 내용을 찾을 수 없습니다."}
    return {"결과": hits, "안내": "출처는 [문서, 쪽] 형식으로 답에 표시하세요."}
