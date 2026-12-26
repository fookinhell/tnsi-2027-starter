import streamlit as st

from app.bootstrap import create_rag, load_corpus

st.header("📚 Questions sourcées")
if "rag" not in st.session_state:                   # indexer une seule fois
    rag = create_rag()
    rag.ingest_documents.execute(load_corpus()[1])
    st.session_state["rag"] = rag
rag = st.session_state["rag"]

if question := st.chat_input("Posez une question sur votre corpus..."):
    st.chat_message("user").markdown(question)
    reply = rag.ask_with_rag.execute(question)
    with st.chat_message("assistant"):
        (st.warning if reply.is_abstention else st.markdown)(reply.answer)
        for source in reply.sources:
            with st.expander(f"{source.source_name} · {source.chunk_id} · {source.score:.2f}"):
                st.write(source.passage)
