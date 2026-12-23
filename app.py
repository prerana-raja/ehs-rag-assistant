"""Streamlit UI: streamlit run app.py"""
import streamlit as st
from src.ingest import load_chunks, DOCS_DIR
from src.retriever import Retriever
from src.generate import answer

st.set_page_config(page_title="EHS Assistant", page_icon="🦺")

st.markdown("""
<style>
.hero {padding: 2rem; border-radius: 18px; margin-bottom: 1.2rem;
       background: linear-gradient(135deg, #ff8a3d, #d9365b);}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2.1rem;}
.hero p {color: #fff; margin: .5rem 0 0; opacity: .92;}
.stButton button {border-radius: 999px; width: 100%;}
</style>
<div class="hero">
  <h1>🦺 EHS Procedure Assistant</h1>
  <p>Ask a safety question and get an answer with its sources.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_retriever():
    return Retriever(load_chunks(DOCS_DIR))


try:
    retriever = get_retriever()
except (ValueError, FileNotFoundError) as e:
    st.error(str(e))
    st.stop()

st.markdown("""
This assistant answers workplace **Environment, Health & Safety (EHS)**
questions using a small set of sample procedure documents.
""")

with st.expander("How it works"):
    st.markdown("""
1. **Search:** your question is matched against the documents using TF-IDF.
2. **Answer:** Gemini writes a reply using only the matching passages.
3. **Sources:** the passages used are listed so you can check the answer.

If Gemini is unavailable, the app shows the best matching passages instead.

Built with Python, scikit-learn, Streamlit and the Gemini API.
""")

with st.sidebar:
    st.header("Documents")
    for name in ["Hot work", "Incident reporting", "Lockout / tagout",
                 "Permit to work", "PPE policy"]:
        st.markdown(f"📄 {name}")
    st.caption("Sample content is fictional.")


def ask(text):
    st.session_state.q = text


examples = [
    ("🔥 Hot work", "When is a hot work permit required?"),
    ("🔒 Lockout", "What are the steps for lockout/tagout?"),
    ("🚨 Incidents", "How do I report an incident?"),
]
for col, (label, question) in zip(st.columns(3), examples):
    col.button(label, on_click=ask, args=(question,))

q = st.text_input("Your question", key="q", placeholder="Type a safety question...")
if q:
    hits = retriever.search(q)
    with st.spinner("Checking the procedures..."):
        reply = answer(q, hits)
    with st.container(border=True):
        st.markdown(reply)
    if hits:
        st.subheader("Sources")
        for i, (c, s) in enumerate(hits, 1):
            with st.expander(f"[{i}] {c.label} · score {s:.2f}"):
                st.write(c.text)