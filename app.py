from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()


def load_documents():
    txt_loader = DirectoryLoader("docs", glob="*.txt", loader_cls=TextLoader)
    pdf_loader = DirectoryLoader("docs", glob="*.pdf", loader_cls=PyPDFLoader)

    documents = txt_loader.load() + pdf_loader.load()
    return documents


def create_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def get_vectorstore(chunks):
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if os.path.exists("faiss_index"):
        vectorstore = FAISS.load_local(
            "faiss_index",
            embedding_model,
            allow_dangerous_deserialization=True
        )
        print("Loaded existing FAISS index")
    else:
        vectorstore = FAISS.from_documents(chunks, embedding_model)
        vectorstore.save_local("faiss_index")
        print("Created and saved new FAISS index")

    return vectorstore


def create_llm():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    )

    return llm


def answer_question(query, vectorstore, llm, messages):
    chat_history = "\n".join([
        f"{message['role']}: {message['content']}"
        for message in messages
        if message["role"] != "system"
    ])

    retrieval_query_prompt = f"""
Given the conversation history and the latest user question, rewrite the latest question as a standalone search query.

Conversation History:
{chat_history}

Latest Question:
{query}

Standalone Search Query:
"""

    rewritten_query = llm.invoke(retrieval_query_prompt).content

    results = vectorstore.similarity_search(rewritten_query, k=3)

    context = "\n\n".join([result.page_content for result in results])

    user_message = f"""
Conversation History:
{chat_history}

Document Context:
{context}

User Question:
{query}

Instructions:
- If the question relates to the document context, answer using the context.
- Use the conversation history to understand follow-up questions.
- If the context does not answer the question but the question is general knowledge, answer using your own knowledge.
- If the user asks specifically about the documents and the answer is not in them, say you don't know based on the documents.
"""

    messages.append({
        "role": "user",
        "content": query
    })

    answer = llm.invoke([
        {
            "role": "system",
            "content": "You are a helpful AI assistant with RAG capabilities."
        },
        {
            "role": "user",
            "content": user_message
        }
    ])

    messages.append({
        "role": "assistant",
        "content": answer.content
    })

    return answer.content


def main():
    documents = load_documents()
    print("Loaded documents:", len(documents))

    chunks = create_chunks(documents)
    print("Created chunks:", len(chunks))

    vectorstore = get_vectorstore(chunks)
    llm = create_llm()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant with RAG capabilities. If the user's question is about the uploaded documents, use the provided document context. If the question is general knowledge and not answered by the documents, answer from your own knowledge. Be clear when you are using document context versus general knowledge."
        }
    ]

    while True:
        query = input("Ask a question: ")

        if query.lower() == "bye":
            print("Goodbye!")
            break

        answer = answer_question(query, vectorstore, llm, messages)
        print("Answer:", answer)


if __name__ == "__main__":
    main()