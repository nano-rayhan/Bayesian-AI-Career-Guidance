import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from bayesian_engine import (
    CAREERS, exact_inference, approximate_inference,
    evidence_from_profile, explain_evidence
)

st.set_page_config(page_title="Bayesian Career Guidance", page_icon="🧭", layout="wide")

st.title("🧭 Bayesian AI-Based Career Guidance Expert System")
st.caption("An uncertainty-aware decision agent using a Bayesian Network and probabilistic inference.")

with st.sidebar:
    st.header("Student Profile")
    student_name = st.text_input("Student name", "Student")
    degree = st.selectbox("Degree", ["BSc in CSE", "BSc in IT", "Other"])
    gpa = st.slider("GPA (out of 4.00)", 0.0, 4.0, 3.2, 0.1)
    programming = st.select_slider("Programming skill", options=[1, 2, 3, 4], value=2,
                                   format_func=lambda x: {1:"Beginner",2:"Basic",3:"Intermediate",4:"Advanced"}[x])
    math_skill = st.select_slider("Math & Statistics skill", options=[1, 2, 3, 4], value=2,
                                  format_func=lambda x: {1:"Beginner",2:"Basic",3:"Intermediate",4:"Advanced"}[x])
    interests = st.multiselect(
        "Career interests",
        CAREERS,
        default=["Software Engineering"]
    )
    method = st.radio("Inference method", ["Exact inference", "Approximate inference"])
    samples = 20000
    if method == "Approximate inference":
        samples = st.slider("Monte Carlo samples", 1000, 100000, 20000, 1000)

evidence = evidence_from_profile(gpa, programming, math_skill, interests)
result = (exact_inference(evidence) if method == "Exact inference"
          else approximate_inference(evidence, samples=samples))

st.subheader(f"Career analysis for {student_name}")
st.write(f"**Degree:** {degree}")
st.info("The model estimates career suitability from the selected evidence. These probabilities are educational model outputs, not guaranteed job outcomes.")

left, right = st.columns([1.2, 1])
with left:
    st.markdown("### Career suitability probabilities")
    df = pd.DataFrame({
        "Career": list(result.probabilities.keys()),
        "Probability": [100*v for v in result.probabilities.values()]
    }).sort_values("Probability", ascending=False)
    st.dataframe(df.assign(Probability=df["Probability"].map(lambda x: f"{x:.2f}%")),
                 use_container_width=True, hide_index=True)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(df["Career"][::-1], df["Probability"][::-1])
    ax.set_xlabel("Posterior probability (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.25)
    st.pyplot(fig, clear_figure=True)

with right:
    st.markdown("### Best current match")
    best = max(result.probabilities, key=result.probabilities.get)
    st.metric("Top recommended career", best, f"{result.probabilities[best]*100:.1f}%")
    st.write("**Why this result?**")
    for item in explain_evidence(evidence):
        st.write(f"• {item}")
    st.caption(f"Method: {result.method}" + (f" | Samples: {result.samples:,}" if result.samples else ""))

st.divider()
st.subheader("Bayesian Network Structure")
st.write("Career is the parent node. Student evidence variables are conditionally independent given the career hypothesis (Naive Bayes assumption).")
G = nx.DiGraph()
G.add_node("Career")
nodes = [
    "GPA Level", "Programming Level", "Math Level",
    "Interest: Software", "Interest: AI", "Interest: Networking"
]
for node in nodes:
    G.add_edge("Career", node)

pos = {
    "Career": (0, 0),
    "GPA Level": (-2, 1.3),
    "Programming Level": (-1.2, 1.3),
    "Math Level": (-0.4, 1.3),
    "Interest: Software": (0.4, 1.3),
    "Interest: AI": (1.2, 1.3),
    "Interest: Networking": (2, 1.3),
}
fig2, ax2 = plt.subplots(figsize=(11, 3.5))
nx.draw_networkx(G, pos, ax=ax2, node_size=2600, node_color="#cfe8ff",
                 edge_color="#526477", arrows=True, arrowsize=18,
                 font_size=8, font_weight="bold")
ax2.axis("off")
st.pyplot(fig2, clear_figure=True)

with st.expander("Bayes' theorem and model assumptions"):
    st.latex(r"P(C\\mid E)=\\frac{P(E\\mid C)P(C)}{P(E)}")
    st.write("C = career hypothesis; E = observed student evidence.")
    st.write("Using conditional independence:")
    st.latex(r"P(E\\mid C)=\\prod_i P(E_i\\mid C)")
    st.write("The conditional independence assumption is a simplifying Naive Bayes assumption. The CPT values and priors in this educational prototype are illustrative and should be calibrated using a reliable, representative dataset before real-world deployment.")

st.subheader("Exact vs Approximate Inference")
exact = exact_inference(evidence)
approx = approximate_inference(evidence, samples=20000)
compare = pd.DataFrame({
    "Career": CAREERS,
    "Exact (%)": [100*exact.probabilities[c] for c in CAREERS],
    "Approximate (%)": [100*approx.probabilities[c] for c in CAREERS],
})
compare["Absolute difference"] = (compare["Exact (%)"] - compare["Approximate (%)"]).abs()
st.dataframe(compare.round(2), use_container_width=True, hide_index=True)
st.caption("Approximate results may vary slightly because Monte Carlo sampling is random. A fixed seed is used here for repeatability.")

st.subheader("Suggested next steps")
suggestions = {
    "Software Engineering": ["Strengthen programming and data structures", "Build a small web application", "Learn Git and software testing"],
    "Artificial Intelligence": ["Study mathematics and statistics", "Practice Python data analysis", "Build a beginner machine-learning project"],
    "Networking & Cybersecurity": ["Learn networking fundamentals", "Practice Linux basics", "Study network security concepts in a safe lab"],
}
for step in suggestions[best]:
    st.write(f"• {step}")

st.divider()
st.caption("Academic demonstration project | Bayesian probability is guidance, not a promise of employment.")
