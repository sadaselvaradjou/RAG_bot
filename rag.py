# ============================================================
# RAG (Retrieval Augmented Generation) Chatbot
# Compatible with:
# Python 3.11
# Streamlit 1.49
# LangChain 1.3.x
# GPT-4.1
# ============================================================

# ------------------------------------------------------------
# Imports
# ------------------------------------------------------------

import os
import tempfile

import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_openai import OpenAIEmbeddings

# Vector Database
from langchain_community.vectorstores import FAISS

# ------------------------------------------------------------
# Load Environment Variables
# ------------------------------------------------------------

from dotenv import load_dotenv, find_dotenv

dotenv_path = find_dotenv()



load_dotenv(dotenv_path=dotenv_path, override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


if not OPENAI_API_KEY:
    st.error("❌ OPENAI_API_KEY not found in .env")
    st.stop()

# ------------------------------------------------------------
# Streamlit Page Configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

# ------------------------------------------------------------
# Title
# ------------------------------------------------------------

st.title("📚 PDF RAG Chatbot")

st.write(
    "Upload a PDF and ask questions about its contents."
)

# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:

    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

# ------------------------------------------------------------
# Process Uploaded PDF
# ------------------------------------------------------------

if uploaded_file is not None:

    # Save uploaded PDF temporarily

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.read())
        pdf_path = temp_file.name

    # Load PDF

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    st.success("✅ PDF Loaded")

    st.write(f"Pages : {len(documents)}")

    # Split PDF

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,
        chunk_overlap=200

    )

    chunks = splitter.split_documents(documents)

    st.success("✅ PDF Split Complete")

    st.write(f"Chunks : {len(chunks)}")
# ------------------------------------------------------------
# Create Embeddings
# ------------------------------------------------------------

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OPENAI_API_KEY
)
st.success("✅ Embeddings Created")

# ------------------------------------------------------------
# Create FAISS Vector Database
# ------------------------------------------------------------

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

st.success("✅ FAISS Vector Database Created")

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

st.success("✅ Retriever Ready")

# Chat Model
from langchain_openai import ChatOpenAI

# Prompt
from langchain_core.prompts import ChatPromptTemplate

# Chains
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
# ------------------------------------------------------------
# GPT-4.1
# ------------------------------------------------------------

llm = ChatOpenAI(
    model="gpt-4.1",
    temperature=0,
    api_key=OPENAI_API_KEY,
)

st.success("✅ GPT-4.1 Initialized")

# ------------------------------------------------------------
# Prompt
# ------------------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant.

Answer the user's question ONLY using the provided context.

If the answer is not available in the context,
reply with:

"I couldn't find that information in the uploaded PDF."

Context:
{context}

Question:
{input}
"""
)

st.success("✅ Prompt Created")

# ------------------------------------------------------------
# Retrieval Chain
# ------------------------------------------------------------

document_chain = create_stuff_documents_chain(
    llm,
    prompt,
)

rag_chain = create_retrieval_chain(
    retriever,
    document_chain,
)

st.success("✅ RAG Chain Ready")

# ------------------------------------------------------------
# Ask Questions
# ------------------------------------------------------------

st.divider()

st.header("💬 Ask Questions")

question = st.text_input(
    "Ask a question about the uploaded PDF"
)

if question:

    with st.spinner("Thinking..."):

        response = rag_chain.invoke(
            {
                "input": question
            }
        )

    st.subheader("Answer")

    st.write(response["answer"])

    st.divider()

    st.subheader("Retrieved Context")

    for i, doc in enumerate(response["context"], start=1):

        with st.expander(f"Chunk {i}"):

            st.write(doc.page_content)

            if "page" in doc.metadata:

                st.caption(
                    f"Page: {doc.metadata['page'] + 1}"
                )