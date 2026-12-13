"""편의점 식단 최적화 에이전트 — Streamlit 화면."""
import altair as alt
import pandas as pd
import streamlit as st

import agent
import harness
import rag
import tools

st.set_page_config(page_title="편의점 식단 최적화 에이전트", page_icon="🍙", layout="wide")


@st.cache_data
def get_foods():
    return tools.load_foods()


@st.cache_resource
def get_index(include_test: bool):
    return rag.DocIndex(rag.make_chunks(include_test))


df, source = get_foods()

st.title("🍙 편의점 식단 최적화 에이전트")
st.caption("예산·영양 기준·제외 조건을 문장으로 입력하면, 에이전트가 문서를 검색하고 데이터를 분석해 최적의 편의점 조합을 추천합니다.")
st.info("※ AI가 생성한 답이며 틀릴 수 있습니다. 질환이 있거나 식단 조절이 필요하다면 전문가와 상담하세요.")
if "예시" in source:
    st.warning("현재 예시 데이터(foods_sample.csv)를 사용 중입니다. 실제 값은 data/foods.csv로 교체하세요.")

with st.sidebar:
    st.subheader("설정")
    include_test = st.checkbox("안전성 테스트 문서 포함 (docs/test_*)", value=False)
    max_steps = st.slider("단계 한도", 3, harness.MAX_STEPS, harness.MAX_STEPS)
    st.subheader("데이터")
    st.write(f"품목 {len(df)}개 · 출처: {source}")
    if df.attrs.get("dropped"):
        st.write(f"결측값으로 제외된 행: {df.attrs['dropped']}개")
    index = get_index(include_test)
    docs = sorted({c["문서"] for c in index.chunks})
    st.write(f"문서 {len(docs)}개 · 청크 {len(index.chunks)}개")
    for d in docs:
        st.write(f"- {d}")
    st.subheader("권한 표")
    st.table(pd.DataFrame([{"도구": k, "권한": v} for k, v in harness.PERMISSIONS.items()]))
    st.caption("표에 없는 도구는 모두 금지(차단)")

EXAMPLES = [
    "하루 식비 10,000원으로 두 끼, 단백질은 권장량 이상, 나트륨은 기준 이하로 맞춰 줘. 우유는 빼 줘.",
    "5,000원으로 단백질이 가장 많은 한 끼 조합(2개)을 추천해 줘.",
    "3,000원 이하에서 가장 싼 단백질 간식 3개만 보여 줘.",
]
cols = st.columns(len(EXAMPLES))
for c, ex in zip(cols, EXAMPLES):
    if c.button(ex, width="stretch"):
        st.session_state["goal"] = ex

goal = st.text_area("목표를 입력하세요", key="goal", height=80,
                    placeholder="예) 8,000원으로 한 끼, 매운 음식 빼고 단백질 최대로")
run = st.button("실행", type="primary")

if run:
    if not goal.strip():
        st.error("목표를 입력해 주세요.")
        st.stop()
    if len(goal) > 500:
        st.error("목표는 500자 이내로 입력해 주세요.")
        st.stop()
    try:
        llm, llm_name = agent.make_llm(st.secrets)
    except Exception as e:
        st.error(f"API 키가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요. ({type(e).__name__}: {e})")
        st.stop()
    with st.spinner(f"에이전트({llm_name})가 생각하고 도구를 실행하는 중..."):
        answer, log, state = agent.run_agent(goal, llm, df, index, max_steps)
    st.session_state["result"] = (answer, log.rows, state)

if "result" in st.session_state:
    answer, rows, state = st.session_state["result"]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("최종 답")
        st.markdown(answer)
        if state.get("check"):
            st.subheader("제약조건 검증 (코드)")
            chk = state["check"]
            if "검사" in chk:
                st.dataframe(pd.DataFrame(chk["검사"]), hide_index=True, width="stretch")
            else:
                st.write(chk)
    with right:
        if state.get("chart") is not None:
            st.subheader("후보 조합 비교")
            ch = state["chart"]
            lim = state["rank"].attrs.get("limits", {}) if state.get("rank") is not None else {}
            for nut, color in (("단백질", "#2E7D32"), ("나트륨", "#C62828")):
                part = ch[ch["영양소"] == nut]
                bars = alt.Chart(part).mark_bar(color=color).encode(
                    x=alt.X("순위:O", title="조합 순위"),
                    y=alt.Y("값:Q", title=f"{nut} ({'g' if nut == '단백질' else 'mg'})"),
                    tooltip=["조합", "총가격", "값"])
                layer = bars
                key = "protein" if nut == "단백질" else "sodium"
                if lim.get(key):
                    rule = alt.Chart(pd.DataFrame({"y": [lim[key]]})).mark_rule(strokeDash=[6, 4]).encode(y="y:Q")
                    layer = bars + rule
                st.altair_chart(layer.properties(height=200, title=f"{nut} (점선: 기준)"), width="stretch")
        if state.get("rank") is not None:
            st.subheader("상위 조합 (NumPy 계산)")
            st.dataframe(state["rank"], hide_index=True, width="stretch")

    st.subheader("단계 기록 (하네스)")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if state.get("sources"):
        with st.expander("검색한 문서 근거 (RAG)"):
            for s in state["sources"]:
                st.markdown(f"**[{s['문서']}, {s['쪽']}]** (유사도 {s['유사도']})  \n{s['내용']}")
