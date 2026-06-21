import streamlit as st
import os
import shutil
from app import load_documents, create_chunks, get_vectorstore, create_llm, answer_question

st.title("Media RAG Assistant")
st.write("Upload documents and ask questions about them.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant with RAG capabilities. If the user's question is about the uploaded documents, use the provided document context. If the question is general knowledge and not answered by the documents, answer from your own knowledge."
        }
    ]

if "display_messages" not in st.session_state:
    st.session_state.display_messages = []

uploaded_files = st.file_uploader(
    "Upload Documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    uploaded_signature = tuple(
        (file.name, file.size) for file in uploaded_files
    )

    if st.session_state.get("uploaded_signature") != uploaded_signature:
        st.session_state.uploaded_signature = uploaded_signature

        os.makedirs("docs", exist_ok=True)

        for uploaded_file in uploaded_files:
            file_path = os.path.join("docs", uploaded_file.name)

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

        if os.path.exists("faiss_index"):
            shutil.rmtree("faiss_index")

        with st.spinner("Processing uploaded documents..."):
            documents = load_documents()
            chunks = create_chunks(documents)
            st.session_state.vectorstore = get_vectorstore(chunks)
            st.session_state.llm = create_llm()

        st.success("Uploaded documents processed successfully!")

if "vectorstore" not in st.session_state:
    with st.spinner("Loading existing documents..."):
        documents = load_documents()
        chunks = create_chunks(documents)
        st.session_state.vectorstore = get_vectorstore(chunks)
        st.session_state.llm = create_llm()

    st.success("Documents loaded successfully!")

for message in st.session_state.display_messages:
    st.chat_message(message["role"]).write(message["content"])

query = st.chat_input("Ask a question")

if query:
    st.session_state.display_messages.append({
        "role": "user",
        "content": query
    })

    st.chat_message("user").write(query)

    with st.spinner("Thinking..."):
        answer = answer_question(
            query,
            st.session_state.vectorstore,
            st.session_state.llm,
            st.session_state.messages
        )

    st.session_state.display_messages.append({
        "role": "assistant",
        "content": answer
    })

    st.chat_message("assistant").write(answer)