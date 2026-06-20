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

st.set_page_config(page_title="ML Paper Bot", page_icon="📄", layout="wide")
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "query_reply_history" not in st.session_state: st.session_state.query_reply_history = []
if "index" not in st.session_state: st.session_state.index = None
if "anthropic_client" not in st.session_state: st.session_state.anthropic_client = None
if "papers" not in st.session_state: st.session_state.papers = []
if "chunk_history" not in st.session_state: st.session_state.chunk_history = []

st.title("📄 ML Paper Bot")
st.caption("Search arXiv · Upload PDFs · Chat with your papers")

with st.sidebar:
    st.header("⚙️ Setup")
    user_api_key = st.text_input(label="Anthropic API Key", type="password") #API Key input field
    if user_api_key:
        st.session_state.anthropic_client = anthropic.Anthropic(api_key=user_api_key)
    else:
        st.session_state.anthropic_client = anthropic.Anthropic(api_key = os.getenv("ANTHROPIC_API_KEY"))

    st.divider()
    st.subheader("🔍 Fetch from arXiv")
    query = st.text_input(label="Search arXiv")
    max = st.slider("Max papers", 1, 20, 5)

    if st.button("Fetch Papers"):
        with st.spinner("Fetching..."):
            try:
                papers = fetch_papers(query=query, max_results=max)
                st.session_state.papers = papers
                st.success("Papers fetched!")
            except Exception as e:
                st.error("Could not fetch papers")
                st.session_state.papers = []

    st.divider()
    st.subheader("🗂️ Index")
    if st.button("Build / Rebuild Index"):
        with st.spinner("Building index..."):
            try:
                st.session_state.index = build_index()
                st.success("Index built!")
            except Exception as e:
                st.error("Could not build index")


    if st.session_state.index is None and index_exists():
        if st.button("Load Index"):
            st.session_state.index = load_index()

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

col_chat, col_papers = st.columns([3, 1], gap="large")

with col_papers:
    if st.session_state.papers and len(st.session_state.papers) >= 1:
        st.subheader(f"📚 {len(st.session_state.papers)} Papers")
        for paper in st.session_state.papers:
            with st.expander(paper.title):
                st.markdown(f"Title: {paper.title}\nAuthors: {paper.authors}\nDate: {paper.published} \n Link: {paper.url}")
                if st.button("Summarize", key=f"sum_{paper.arxiv_id}"):
                    with st.spinner("Summarizing..."):
                        try:
                            summary = summarize_paper(paper.title, paper.abstract, st.session_state.anthropic_client)
                            st.markdown(f"Summary:\n{summary}")
                        except Exception as e:
                            st.error("Could not summarize paper")

with col_chat:
    if st.session_state.index is not None:
        st.success("The index is active!")
    else:
        st.error("Build an index in order to use the chat feature!")

    assistant_index = 0
    for msg in st.session_state.query_reply_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if assistant_index < len(st.session_state.chunk_history):
                    with st.expander("📄 View source excerpts"):
                        for i, chunk in enumerate(st.session_state.chunk_history[assistant_index]):
                            st.markdown(f"**Excerpt {i + 1}**")
                            st.markdown(chunk)
                            st.divider()
                assistant_index += 1

    user_input = st.chat_input("Ask a question about your papers...")
    if user_input is not None:
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                chunks = retrieve_chunks(user_input, st.session_state.index, 6)
                st.session_state.chunk_history.append(chunks)
                response, history, query_reply_history = chat(user_input, chunks, st.session_state.chat_history,
                                                              st.session_state.query_reply_history,
                                                              st.session_state.anthropic_client)
                if assistant_index < len(st.session_state.chunk_history):
                    with st.expander("📄 View source excerpts"):
                        for i, chunk in enumerate(st.session_state.chunk_history[-1]):
                            st.markdown(f"**Excerpt {i + 1}**")
                            st.markdown(chunk)
                            st.divider()

                st.session_state.chat_history = history
                st.session_state.query_reply_history = query_reply_history

                st.markdown(response)
                st.rerun()