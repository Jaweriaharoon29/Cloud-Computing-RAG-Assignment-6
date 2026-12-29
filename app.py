import streamlit as st
from dotenv import load_dotenv
from rag import ask

load_dotenv()
st.set_page_config(page_title="Cloud Computing RAG Assistant", page_icon="☁️", layout="centered")
st.title("☁️ Cloud Computing Document Assistant")
st.caption("Ask questions about the indexed documents. Answers include source file and chunk citations.")
question = st.text_input("Your question", placeholder="What are the five essential characteristics of cloud computing?")
if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Searching documents and preparing an answer..."):
        try:
            result = ask(question)
            st.subheader("Answer")
            st.write(result["answer"])
            if result.get("refused"):
                st.info("The documents did not provide sufficient evidence for an answer.")
            if result.get("citations"):
                st.subheader("Citations")
                for citation in result["citations"]:
                    page = f" · page {citation['page']}" if citation.get("page") else ""
                    st.markdown(f"**{citation['source_file']}**{page} · `{citation['chunk_id']}` · similarity `{citation['similarity']}`")
                    st.caption(citation["excerpt"])
            with st.expander("Retrieved chunks"):
                st.json(result.get("retrieved", []))
        except Exception as exc:
            st.error(str(exc))
st.divider()
st.caption("This assistant only uses the local indexed document set. Add or replace documents and rerun ingest.py to rebuild the index.")
