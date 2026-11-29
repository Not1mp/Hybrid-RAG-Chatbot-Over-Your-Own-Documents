import streamlit as st

from hybrid_search import hybrid_search
from answer import generate_answer


st.title("Hybrid RAG Chatbot")

question = st.text_input("Ask a question about your PDF")

if st.button("Ask"):
    question = question.strip()

    if not question:
        st.warning("Please type a question.")
    else:
        with st.spinner("Searching your PDF..."):
            chunks, results = hybrid_search(question)

        if not results:
            st.warning("No passages found.")
        else:
            st.subheader("Source passages")

            for rank, (score, index) in enumerate(results[:5], start=1):
                chunk = chunks[index]
                label = f"[S{rank}] {chunk['file']} | Page {chunk['page']}"

                with st.expander(label):
                    st.write(chunk["text"])

            st.subheader("Answer")

            with st.spinner("Writing your answer..."):
                answer = generate_answer(question, chunks, results)

            st.write(answer)