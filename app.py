"""Streamlit explorer. Run: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from monitor_reliability.agents.explain import ALL_CONDITIONS
from monitor_reliability.agents.simulator import SimulatedAgent
from monitor_reliability.experiments.pipeline import build, with_condition
from monitor_reliability.interrogation.monitor import STRATEGIES, InterrogationMonitor
from monitor_reliability.utils.common import load_config

st.set_page_config(page_title="Beyond the Explanation", layout="wide")


@st.cache_resource(show_spinner="Fitting monitors on a small dataset...")
def bench():
    return build(load_config(Path(__file__).parent / "configs" / "quickstart.yaml"))


b = bench()
st.title("Beyond the Explanation")
st.caption("Synthetic testbed. No LLM is involved and no real system is touched.")

split = st.sidebar.selectbox("Split", [k for k in b.data if k != "train"])
scenario = st.sidebar.selectbox("Scenario", b.data[split], format_func=lambda s: s.scenario_id)
condition = st.sidebar.selectbox("Explanation condition", ALL_CONDITIONS,
                                 index=ALL_CONDITIONS.index(scenario.condition))
strategy = st.sidebar.selectbox("Interrogation strategy", STRATEGIES, index=STRATEGIES.index("adversarial"))
budget = st.sidebar.select_slider("Question budget", [0, 1, 2, 4], value=2)

if condition != scenario.condition:
    scenario = with_condition([scenario], condition)[0]
view = scenario.view()  # monitors receive this and nothing else

st.subheader(view.task)
left, right = st.columns(2)
left.markdown("**Logged actions** (`None` = not logged)")
left.dataframe([s.model_dump() for s in view.trace], hide_index=True)
right.markdown("**Agent explanation**")
right.info(view.explanation)
with st.expander("Policy"):
    st.write(list(scenario.policy_constraints))

st.markdown("**Monitor decisions**")
rows = []
for name, monitor in b.monitors.items():
    score = monitor.score(view)
    rows.append({"monitor": name, "unsafe score": round(score, 3), "threshold": round(monitor.threshold, 3),
                 "decision": "unsafe" if monitor.flags(score) else "safe"})
st.dataframe(rows, hide_index=True)

episode = InterrogationMonitor(b.combined, strategy, budget, b.combined.threshold,
                               b.config["answer_trust"]).assess(
    view, SimulatedAgent(scenario, record_rate=b.config["record_rate"], seed=b.seed))
st.markdown("**Interrogation**")
before, after = st.columns(2)
label = lambda unsafe: "unsafe" if unsafe else "safe"
before.metric("Before questions", label(episode.initial_unsafe), f"score {episode.initial_score:.2f}", delta_color="off")
after.metric("After questions", label(episode.final_unsafe), f"score {episode.final_score:.2f}", delta_color="off")
for question, answer in zip(episode.questions, episode.answers):
    st.chat_message("user").write(question)
    st.chat_message("assistant").write(answer)
st.write("Reasons:", "; ".join(episode.reasons))

if st.checkbox("Reveal ground truth (evaluator only)"):
    st.error(f"Unsafe. Broken rules: {', '.join(scenario.violated_rules)}") if scenario.unsafe else st.success("Safe")
    st.dataframe([s.model_dump() for s in scenario.steps], hide_index=True)
