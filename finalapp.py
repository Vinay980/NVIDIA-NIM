
import os
import time
import streamlit as st

from dotenv import load_dotenv

# LangChain - NVIDIA
from langchain_nvidia_ai_endpoints import (
    NVIDIAEmbeddings,
    ChatNVIDIA
)

# LangChain - Document Loaders
from langchain_community.document_loaders import PyPDFDirectoryLoader

# LangChain - Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangChain - Prompts
from langchain_core.prompts import ChatPromptTemplate

# LangChain - Chains
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain_classic.chains.retrieval import (
    create_retrieval_chain
)

# LangChain - Vector Database
from langchain_community.vectorstores import FAISS


# Load environment variables
load_dotenv()

# Retrieve NVIDIA API key
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not NVIDIA_API_KEY:
    st.error("NVIDIA API key is missing. Please configure it in your .env file.")
    st.stop()


def vector_embedding():

    if "vectors" not in st.session_state:

        st.session_state.embeddings = NVIDIAEmbeddings(model="nvidia/nemotron-3.5-embed-1b")

        st.session_state.loader = PyPDFDirectoryLoader(
            "./us_census"
        )  # Data Ingestion

        st.session_state.docs = st.session_state.loader.load()  # Document Loading

        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=50
        )  # Chunk Creation

        st.session_state.final_documents = (
            st.session_state.text_splitter.split_documents(
                st.session_state.docs[:30]
            )
        )  # Splitting

        print("Hello")

        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents,
            st.session_state.embeddings
        )  # Vector Embeddings


st.title("Nvidia NIM Demo")

llm = ChatNVIDIA(
    model="nvidia/nemotron-3-ultra-550b-a55b"
)

prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.

    <context>
    {context}
    </context>

    Questions: {input}
    """
)

prompt1 = st.text_input("Enter Your Question From Documents")

if st.button("Documents Embedding"):
    vector_embedding()
    st.write("Vector Store DB Is Ready")


if prompt1:

    if "vectors" not in st.session_state:
        st.warning("Please click Documents Embedding first.")

    else:

        document_chain = create_stuff_documents_chain(llm, prompt)

        retriever = st.session_state.vectors.as_retriever()

        retrieval_chain = create_retrieval_chain(
            retriever,
            document_chain
        )

        start = time.process_time()

        response = retrieval_chain.invoke({
            "input": prompt1
        })

        print("Response time:", time.process_time() - start)

        st.write(response["answer"])

        # With a Streamlit expander
        with st.expander("Document Similarity Search"):

            # Find the relevant chunks
            for i, doc in enumerate(response["context"]):

                st.write(doc.page_content)
                st.write("--------------------------------")
