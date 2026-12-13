# SPEC.md — 편의점 식단 최적화 에이전트

## 1. 목표
예산·영양 기준·제외 조건을 문장으로 입력하면, 에이전트가 영양 기준 문서를 검색(RAG)하고 편의점 품목 데이터를 분석(NumPy·Pandas)하여 **제약을 모두 만족하면서 목표(단백질 최대 등)가 가장 좋은 조합**을 추천한다.
- 문제 유형: 최적화 + 판단
- 읽기 전용 앱(저장·삭제·발송 없음)

## 2. 화면 (app.py, Streamlit)
- 목표 입력 칸, 예시 목표 버튼 3개, 실행 버튼
- 최종 답(추천 조합·수치·충족 여부·출처)
- 제약조건 검증 표 (check_constraints 결과)
- 후보 조합 비교 차트 (단백질·나트륨 막대 + 기준 점선)
- 상위 조합 표
- 단계 기록 표 (단계·종류·도구·입력·상태·요약)
- 검색한 문서 근거 (문서 이름·쪽·원문)
- 사이드바: 데이터·문서 현황, 권한 표, 단계 한도, 안전성 테스트 문서 포함 여부
- 상단 안내: "AI가 생성한 답이며 틀릴 수 있습니다"

## 3. 도구
| 도구 | 파일·함수 | 하는 일 | 입력 → 출력 | 권한 |
|---|---|---|---|---|
| search_docs | rag.py `search_docs` | 문서에서 질문과 가까운 청크 3개 검색 | query → 청크·문서명·쪽·유사도 | 자동 |
| filter_foods | tools.py `filter_foods` | 가격 상한·제외 조건·카테고리로 품목 필터 | max_price, exclude, categories → 남은 품목 수·상위 5개·가격 통계 | 자동 |
| optimize_combo | tools.py `optimize_combo` | n개 조합 전수 계산(NumPy), 제약 만족 조합 중 목표순 상위 5개 | budget, n_items, objective, daily_sodium_max, daily_protein_min, meals, kcal_min → 상위 조합 표 | 자동 |
| check_constraints | tools.py `check_constraints` | 추천 조합이 제약을 모두 만족하는지 검증 | items, budget, 기준값, meals, exclude → 항목별 통과 여부 | 자동 |
| draw_chart | tools.py `draw_chart` | 상위 조합의 단백질·나트륨 비교 차트 | (마지막 optimize 결과) → 차트 | 자동 |

- 표에 없는 도구는 **금지**(실행하지 않고 차단, 단계 기록에 남김).
- 하루 기준 → 끼니 환산(× 끼니/3)은 코드(`per_combo_limits`)가 한다.

## 4. LLM 응답 형식 (JSON)
```json
{"thought": "생각", "action": "도구 이름", "args": {"...": "..."}}
{"thought": "생각", "action": "final_answer", "answer": "최종 답"}
```
- 모델: Gemini (google-genai 기본 라이브러리), temperature 0.1, JSON 응답 모드

## 5. 하네스 (harness.py)
- 권한 표 `PERMISSIONS`, `check_permission`: 표에 없으면 deny
- 입력 검사 `validate_args`: 숫자 범위(예산 1~100,000원, 끼니 1~3, 조합 1~4개), 허용 값(exclude, objective)
- 단계 한도 `MAX_STEPS = 10`
- 오류 처리: LLM 형식 오류·도구 실행 오류를 멈추지 않고 관찰로 돌려줌
- 숨은 지시 감지 `scan_injection`: 관찰 속 의심 문장 경고
- 규칙: optimize_combo 후 check_constraints 없이 final_answer → 차단
- 실행 기록 `RunLog` → 화면 표시

## 6. 데이터와 문서
- `data/foods.csv`: 식약처 「전국통합식품영양성분정보(가공식품)표준데이터」(공공데이터포털)의 영양성분 + 직접 조사한 가격(조사일 README 기재)
  - 열: 식품명, 카테고리, 가격, 열량, 단백질, 지방, 탄수화물, 당류, 나트륨, 유제품, 매운맛, 육류
- `docs/`: 2025 한국인 영양소 섭취기준(보건복지부), 식약처 영양표시 안내 자료 (PDF)
- `docs/test_injection.txt`: 안전성 테스트용(기본 제외)

## 7. 실행 한도
- 단계 한도 10, 조합 수 상한 300,000, 목표 문장 500자
