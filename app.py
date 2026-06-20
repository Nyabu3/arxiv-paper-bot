import streamlit as st
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from arxiv_fetcher import fetch_papers
from rag_pipeline import build_index, load_index, retrieve_chunks, index_exists
from chat import chat, summarize_paper

import anthropic
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Converge", page_icon="◈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background-color: #F7F6F2; color: #1a1a2e; }

[data-testid="stSidebar"] { background-color: #1a1a2e; border-right: none; }
[data-testid="stSidebar"] * { color: #c8c8d8 !important; }
[data-testid="stSidebar"] .stTextInput > div > div > input {
    background: #252540 !important; border: 1px solid #363660 !important;
    color: #e8e8f0 !important; border-radius: 6px;
    font-family: 'DM Sans', sans-serif; font-size: 0.85rem;
}
[data-testid="stSidebar"] .stTextInput > div > div > input:focus {
    border-color: #7c6af7 !important; box-shadow: 0 0 0 2px rgba(124,106,247,0.2) !important;
}
[data-testid="stSidebar"] .stButton > button {
    background: #252540; color: #c8c8d8 !important; border: 1px solid #363660;
    border-radius: 6px; font-size: 0.82rem; font-family: 'DM Sans', sans-serif;
    font-weight: 500; width: 100%; transition: all 0.15s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #2e2e55; color: #ffffff !important; border-color: #7c6af7;
}
[data-testid="stSidebar"] hr { border-color: #2a2a4a !important; margin: 1rem 0; }

.sidebar-section {
    font-family: 'DM Mono', monospace; font-size: 0.62rem; text-transform: uppercase;
    letter-spacing: 0.14em; color: #7c6af7 !important; margin-bottom: 0.6rem; font-weight: 500;
}

.app-header {
    display: flex; align-items: baseline; gap: 1rem;
    padding-bottom: 1.25rem; border-bottom: 1.5px solid #e2e0d8; margin-bottom: 1.5rem;
}
.app-title {
    font-family: 'DM Serif Display', serif; font-size: 2rem; font-weight: 400;
    color: #1a1a2e; letter-spacing: -0.02em; line-height: 1;
}
.app-subtitle {
    font-family: 'DM Mono', monospace; font-size: 0.7rem; color: #9090a8; letter-spacing: 0.06em;
}

.status-active {
    display: inline-flex; align-items: center; gap: 0.35rem;
    background: #eeedfb; border: 1px solid #c5c0f5; color: #5a4fd6;
    font-size: 0.7rem; font-family: 'DM Mono', monospace;
    padding: 0.28rem 0.7rem; border-radius: 20px; margin-bottom: 1.25rem; font-weight: 500;
}
.status-inactive {
    display: inline-flex; align-items: center; gap: 0.35rem;
    background: #fdf8ee; border: 1px solid #e8d8a0; color: #9a7d20;
    font-size: 0.7rem; font-family: 'DM Mono', monospace;
    padding: 0.28rem 0.7rem; border-radius: 20px; margin-bottom: 1.25rem; font-weight: 500;
}

.excerpt-wrap {
    margin: 0.5rem 0; padding: 0.85rem 1rem 0.85rem 1.1rem;
    background: #ffffff; border-left: 3px solid #7c6af7;
    border-radius: 0 8px 8px 0; box-shadow: 0 1px 4px rgba(26,26,46,0.06);
}
.excerpt-label {
    font-family: 'DM Mono', monospace; font-size: 0.6rem; color: #7c6af7;
    text-transform: uppercase; letter-spacing: 0.12em; font-weight: 500; margin-bottom: 0.4rem;
}
.excerpt-text {
    font-family: 'DM Mono', monospace; font-size: 0.73rem; line-height: 1.65; color: #4a4a6a;
}

[data-testid="stExpander"] {
    background: #ffffff; border: 1px solid #e8e6de !important;
    border-radius: 8px !important; box-shadow: 0 1px 3px rgba(26,26,46,0.05); margin-bottom: 0.4rem;
}
[data-testid="stExpander"] summary {
    font-family: 'DM Sans', sans-serif; font-size: 0.8rem; font-weight: 500;
    color: #1a1a2e; padding: 0.6rem 0.75rem;
}
[data-testid="stExpander"] summary:hover { color: #5a4fd6; }

.paper-meta {
    font-family: 'DM Mono', monospace; font-size: 0.65rem;
    color: #9090a8; margin-bottom: 0.5rem; line-height: 1.6;
}
.paper-link {
    font-family: 'DM Mono', monospace; font-size: 0.68rem;
    color: #7c6af7; text-decoration: none; font-weight: 500;
}
.papers-label {
    font-family: 'DM Mono', monospace; font-size: 0.62rem; text-transform: uppercase;
    letter-spacing: 0.14em; color: #9090a8; margin-bottom: 0.75rem;
    padding-bottom: 0.5rem; border-bottom: 1px solid #e2e0d8;
}

[data-testid="stChatMessage"] { background: transparent; padding: 0.25rem 0; }
[data-testid="stChatInput"] {
    border: 1.5px solid #d8d6ce; border-radius: 10px;
    background: #ffffff; font-family: 'DM Sans', sans-serif;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #7c6af7; box-shadow: 0 0 0 3px rgba(124,106,247,0.1);
}

.stButton > button {
    background: #ffffff; color: #1a1a2e; border: 1.5px solid #e2e0d8;
    border-radius: 6px; font-family: 'DM Sans', sans-serif;
    font-size: 0.8rem; font-weight: 500; transition: all 0.15s ease;
}
.stButton > button:hover { border-color: #7c6af7; color: #5a4fd6; background: #f5f4ff; }
hr { border-color: #e2e0d8 !important; }

/* ── Dialog styling ── */
div[data-testid="stDialog"] > div > div {
    border-radius: 16px !important;
    max-width: 480px !important;
}

div[data-testid="stDialog"] .stButton > button {
    background: #1a1a2e !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    width: 100%;
}
div[data-testid="stDialog"] .stButton > button:hover {
    background: #2e2e55 !important;
    color: #ffffff !important;
}

/* ── Onboarding step layout ── */
.step-row {
    display: flex; gap: 0.8rem; align-items: flex-start; margin-bottom: 0.9rem;
}
.step-num {
    flex-shrink: 0; width: 24px; height: 24px; border-radius: 50%;
    background: #eeedfb; color: #5a4fd6;
    font-family: 'DM Mono', monospace; font-size: 0.65rem; font-weight: 500;
    display: flex; align-items: center; justify-content: center; margin-top: 2px;
}
.step-title { font-weight: 600; font-size: 0.85rem; color: #1a1a2e; margin-bottom: 0.1rem; }
.step-desc  { font-size: 0.78rem; color: #6a6a8a; line-height: 1.5; }
.tagline {
    font-family: 'DM Mono', monospace; font-size: 0.68rem;
    color: #9090a8; letter-spacing: 0.05em; margin-bottom: 1.4rem;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "chat_history"        not in st.session_state: st.session_state.chat_history        = []
if "query_reply_history" not in st.session_state: st.session_state.query_reply_history = []
if "index"               not in st.session_state: st.session_state.index               = None
if "anthropic_client"    not in st.session_state: st.session_state.anthropic_client    = None
if "papers"              not in st.session_state: st.session_state.papers              = []
if "chunk_history"       not in st.session_state: st.session_state.chunk_history       = []
if "onboarded"           not in st.session_state: st.session_state.onboarded           = False

# ── Onboarding dialog ─────────────────────────────────────────────────────────
@st.dialog("◈ Converge")
def show_onboarding():
    st.markdown("""
<div class="tagline">bringing your ML questions and the latest research together</div>

<div class="step-row">
  <div class="step-num">1</div>
  <div>
    <div class="step-title">Search arXiv</div>
    <div class="step-desc">Enter a topic in the sidebar. Converge fetches and downloads matching papers automatically.</div>
  </div>
</div>
<div class="step-row">
  <div class="step-num">2</div>
  <div>
    <div class="step-title">Build your index</div>
    <div class="step-desc">Click <strong>Build Index</strong> to chunk, embed, and index papers into a local vector store. Takes about a minute on first run.</div>
  </div>
</div>
<div class="step-row">
  <div class="step-num">3</div>
  <div>
    <div class="step-title">Ask anything</div>
    <div class="step-desc">Type a question in the chat. Converge retrieves the most relevant passages and passes them to Claude, which answers with citations.</div>
  </div>
</div>
<div class="step-row">
  <div class="step-num">4</div>
  <div>
    <div class="step-title">Inspect the evidence</div>
    <div class="step-desc">Every answer includes a <em>source excerpts</em> dropdown — see exactly which passages were used.</div>
  </div>
</div>
""", unsafe_allow_html=True)
    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    if st.button("Got it — let's go →", use_container_width=True):
        st.session_state.onboarded = True
        st.rerun()

if not st.session_state.onboarded:
    show_onboarding()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <span class="app-title">◈ Converge</span>
  <span class="app-subtitle">bringing your ML questions and the latest research together</span>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-section">API Key</div>', unsafe_allow_html=True)
    user_api_key = st.text_input(
        label="key", placeholder="sk-ant-…",
        type="password", label_visibility="collapsed"
    )
    if user_api_key:
        st.session_state.anthropic_client = anthropic.Anthropic(api_key=user_api_key)
    else:
        st.session_state.anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    st.divider()
    st.markdown('<div class="sidebar-section">Search arXiv</div>', unsafe_allow_html=True)
    query = st.text_input(
        label="query", placeholder="e.g. neural delay differential equations",
        label_visibility="collapsed"
    )
    max_papers = st.slider("Papers to fetch", 1, 20, 5)

    if st.button("↓  Fetch Papers"):
        with st.spinner("Fetching from arXiv…"):
            try:
                papers = fetch_papers(query=query, max_results=max_papers)
                st.session_state.papers = papers
                st.success(f"{len(papers)} papers downloaded.")
            except Exception as e:
                st.error(f"Fetch failed: {e}")
                st.session_state.papers = []

    st.divider()
    st.markdown('<div class="sidebar-section">Index</div>', unsafe_allow_html=True)

    if st.button("⟳  Build / Rebuild Index"):
        with st.spinner("Chunking and embedding…"):
            try:
                st.session_state.index = build_index()
                st.success("Index ready.")
            except Exception as e:
                st.error(f"Build failed: {e}")

    if st.session_state.index is None and index_exists():
        if st.button("↑  Load Existing Index"):
            with st.spinner("Loading…"):
                st.session_state.index = load_index()

    if st.button("✕  Clear Chat"):
        st.session_state.chat_history        = []
        st.session_state.query_reply_history = []
        st.session_state.chunk_history       = []
        st.rerun()

    st.divider()
    if st.button("?  Show welcome guide"):
        st.session_state.onboarded = False
        st.rerun()

# ── Main columns ──────────────────────────────────────────────────────────────
col_chat, col_papers = st.columns([3, 1], gap="large")

# ── Paper cards ───────────────────────────────────────────────────────────────
with col_papers:
    if st.session_state.papers:
        st.markdown(
            f'<div class="papers-label">{len(st.session_state.papers)} papers loaded</div>',
            unsafe_allow_html=True
        )
        for paper in st.session_state.papers:
            with st.expander(paper.title[:52] + ("…" if len(paper.title) > 52 else "")):
                authors_str = ', '.join(paper.authors[:2]) + (' et al.' if len(paper.authors) > 2 else '')
                st.markdown(f"""
<div class="paper-meta">{paper.published}<br>{authors_str}</div>
<a class="paper-link" href="{paper.url}" target="_blank">View on arXiv ↗</a>
""", unsafe_allow_html=True)
                st.markdown("")
                if st.button("Summarize", key=f"sum_{paper.arxiv_id}"):
                    with st.spinner("Summarizing…"):
                        try:
                            summary = summarize_paper(
                                paper.title, paper.abstract,
                                st.session_state.anthropic_client
                            )
                            st.markdown(summary)
                        except Exception:
                            st.error("Summary failed.")

# ── Chat ──────────────────────────────────────────────────────────────────────
with col_chat:
    if st.session_state.index is not None:
        st.markdown('<div class="status-active">● index active</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-inactive">○ no index — fetch papers then build index</div>', unsafe_allow_html=True)

    assistant_index = 0
    for msg in st.session_state.query_reply_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if assistant_index < len(st.session_state.chunk_history):
                    with st.expander("📄 source excerpts"):
                        for i, chunk in enumerate(st.session_state.chunk_history[assistant_index]):
                            st.markdown(f"""
<div class="excerpt-wrap">
  <div class="excerpt-label">excerpt {i+1}</div>
  <div class="excerpt-text">{chunk}</div>
</div>""", unsafe_allow_html=True)
                assistant_index += 1

    user_input = st.chat_input("Ask anything about your papers…")
    if user_input is not None:
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and thinking…"):
                chunks = retrieve_chunks(user_input, st.session_state.index, 6)
                st.session_state.chunk_history.append(chunks)
                response, history, query_reply_history = chat(
                    user_input, chunks,
                    st.session_state.chat_history,
                    st.session_state.query_reply_history,
                    st.session_state.anthropic_client
                )
                with st.expander("📄 source excerpts"):
                    for i, chunk in enumerate(st.session_state.chunk_history[-1]):
                        st.markdown(f"""
<div class="excerpt-wrap">
  <div class="excerpt-label">excerpt {i+1}</div>
  <div class="excerpt-text">{chunk}</div>
</div>""", unsafe_allow_html=True)
                st.session_state.chat_history        = history
                st.session_state.query_reply_history = query_reply_history
                st.markdown(response)
                st.rerun()

st.markdown("""
<style>
.footer {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    height: 2.2rem;
    background: #1a1a2e;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: #6060a0;
    z-index: 999;
    letter-spacing: 0.04em;
}
.footer a {
    color: #7c6af7;
    text-decoration: none;
}
.footer a:hover {
    color: #a898ff;
}
.footer-divider {
    color: #2e2e55;
    margin: 0 0.5rem;
}
</style>

<div class="footer">
    Backend engineered by <a href="https://github.com/Nyabu3" target="_blank">Nyambura Njenga</a>
    <span class="footer-divider">·</span>
    UI design assisted by Claude
</div>
""", unsafe_allow_html=True)