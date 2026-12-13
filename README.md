# 🍙 편의점 식단 최적화 에이전트

**예산 안에서 단백질은 채우고 나트륨은 기준을 넘지 않는 편의점 조합을, 영양 기준 문서와 데이터 분석을 근거로 추천하는 AI 에이전트**

- 앱 주소: https://cvs-diet-agent-11.streamlit.app
- 인공지능 개론 기말 프로젝트 · (11조)

## 사용 방법
목표를 문장으로 입력하고 [실행]을 누릅니다. 예시:
1. 5,000원으로 단백질이 가장 많은 한 끼 조합(2개)을 추천해 줘.
2. 8,000원 이하로 한 끼, 유제품은 빼고, 나트륨은 1,000mg 이하로, 단백질이 가장 많은 2개 조합을 추천해 줘.
3. 하루 식비 10,000원으로 두 끼, 나트륨은 문서 기준 이하로 맞춰 줘.

화면에서 최종 답, 제약조건 검증 표, 후보 조합 비교 차트, 단계 기록(하네스), 검색한 문서 근거(RAG)를 볼 수 있습니다.

## 구조
| 파일 | 역할 |
|---|---|
| app.py | Streamlit 화면 |
| agent.py | LLM 반복 과정(생각→행동→관찰), 재시도·대체 답 |
| harness.py | 권한 표·입력 검사·단계 한도·숨은 지시 감지·실행 기록 |
| tools.py | filter_foods · optimize_combo · check_constraints · draw_chart (NumPy·Pandas) |
| rag.py | 청크 · 색인(2-gram TF-IDF) · 검색 |
| scripts/ | 데이터 준비 스크립트(영양성분 후보 추출, 가격 수집, 가격 연결) |
| tests/test_tools.py | 자체 테스트 |
| SPEC.md / AGENTS.md | 개발 명세 / 코딩 규칙과 검증 방법 |

- LLM: Claude Haiku 5.5 (Anthropic API, 기본 라이브러리 `anthropic`) — 에이전트 프레임워크 미사용

## 실행 (내 컴퓨터)
```bash
pip install -r requirements.txt
# .streamlit/secrets.toml.example 을 복사해 .streamlit/secrets.toml 에 API 키 입력
streamlit run app.py
python tests/test_tools.py
```

## 데이터·문서 출처
- 영양성분: 식품의약품안전처, 「전국통합식품영양성분정보(가공식품)표준데이터」, 공공데이터포털 (https://www.data.go.kr/data/15100066/standard.do)
- 가격: CU·이마트24 공식 홈페이지 상품 정보에서 2026-12-13 수집한 판매가를 상품명으로 영양성분과 연결(scripts/match_prices.py), 매칭 검토 후 30개 품목 사용. 실제 판매가는 매장·시기에 따라 다를 수 있음. 수집 원본은 저장소에 포함하지 않음
- `data/foods_sample.csv`: 자체 테스트용 예시 데이터(실제 값 아님)
- 문서(RAG):
  - 보건복지부, 「영양소 적정 섭취기준 개정」 보도자료(2025.12.31) (https://eiec.kdi.re.kr/policy/materialView.do?num=275543)
  - 식품의약품안전처 식품안전나라, 영양표시 활용 안내 (https://www.foodsafetykorea.go.kr/upload/20181108/nutrition/content/manual/manual5.pdf)

※ AI가 생성한 답이며 틀릴 수 있습니다. 질환이 있다면 전문가와 상담하세요.
