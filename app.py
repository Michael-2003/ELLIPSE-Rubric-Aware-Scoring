"""Launch from the repository root with python -m streamlit run app.py."""
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st
import yaml

from src.scorer import Scorer


ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRITERIA = CONFIG["scoring"]["criteria"]
LABELS = {"A": "A · Full rubric", "B": "B · Names only", "C": "C · Shuffled rubric"}
CHECKS = {"exact_match": "Exact match", "not_verbatim": "Not verbatim", "missing": "Missing"}
EXAMPLE = """Should schools allow phones during lunch? I believe they should, because students sometimes need to contact their families.

Last week, my bus was late. I sent my parents a message so they would know when to pick me up. Many students needs the same opportunity.

However, phones can also distract people. A few of my friends spends alot of time watching videos instead of talking to each other.

For these reasons, schools should allow phones during lunch and ask students to put them away before class."""


def reset(text=""):
    st.session_state.essay = text
    st.session_state.results = {}


def score(essay, conditions):
    results = {}
    st.session_state.results = results
    try:
        scorer = Scorer()
        scorer.model_client.check_connection()
    except Exception as exc:
        st.error(f"Could not start the scorer. Check Ollama and the project files. {exc}")
        return

    for i, code in enumerate(conditions, 1):
        with st.spinner(f"Scoring {i} of {len(conditions)} · {LABELS[code]}"):
            start = perf_counter()
            try:
                result = scorer.score_essay(
                    essay=essay, condition=code, essay_id="live_demo",
                    seed=CONFIG["project"]["seed"]
                )
                if result["status"] == "success":
                    results[code] = result, perf_counter() - start
                else:
                    st.error(LABELS[code] + " — " + " ".join(result["validation_errors"]))
            except Exception as exc:
                st.error(f"{LABELS[code]} failed. {exc}")


def show_results(results):
    st.subheader("Criterion scores")
    table = {"Criterion": CRITERIA}
    for code, (result, seconds) in results.items():
        table[LABELS[code]] = [result["scores"][name]["score"] for name in CRITERIA]
        st.caption(f"{LABELS[code]} · {seconds:.1f} seconds · "
                   f"{result['valid_evidence_count']}/{len(CRITERIA)} verbatim quotes")
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("Scores range from 1 to 5. Confidence is the model’s own estimate. "
               "An exact match checks the wording only.")

    name = st.selectbox("Inspect reasoning and evidence", CRITERIA)
    for column, (code, (result, _)) in zip(st.columns(len(results)), results.items()):
        item = result["scores"][name]
        check = result["evidence_checks"][name]
        with column:
            with st.container(border=True):
                st.markdown(f"**{LABELS[code]}**")
                st.metric(name, f"{item['score']:.1f} / 5")
                st.caption(f"Model confidence · {item['confidence']:.0%}")
                st.text(item["justification"])
                st.divider()
                st.markdown(f"**Evidence · {CHECKS[check]}**")
                st.text(item["evidence"] if check != "missing" else "No quote supplied.")


st.set_page_config(page_title="ELLIPSE | Essay scoring", layout="wide")
st.caption("ELLIPSE   /   LIVE DEMO")
st.title("Criterion-level essay scoring")
st.caption(f"Local Ollama · {CONFIG['models']['local']['name']} · Seed {CONFIG['project']['seed']}")
left, right = st.columns([2, 1], gap="large")
with left:
    essay = st.text_area("Student essay", key="essay", height=280,
                         placeholder="Paste an essay here or load the example…")
    st.caption(f"{len(essay.split())} words")
with right:
    choice = st.radio("Scoring condition", [*LABELS.values(), "Compare all three"])
    conditions = list(LABELS) if choice == "Compare all three" else [choice[0]]
    st.caption("Comparison makes three calls in sequence." if len(conditions) > 1
               else "One call scores all six criteria.")
    submit = st.button("Score essay", type="primary", disabled=not essay.strip(), width="stretch")
    a, b = st.columns(2)
    a.button("Load example", on_click=reset, args=(EXAMPLE,), width="stretch")
    b.button("Clear", on_click=reset, width="stretch")

# Only display results for the current essay and condition selection.
request = (essay, choice)
if st.session_state.get("request") != request:
    st.session_state.results = {}
    st.session_state.request = request
if submit and essay.strip():
    score(essay, conditions)
if st.session_state.results:
    show_results(st.session_state.results)
