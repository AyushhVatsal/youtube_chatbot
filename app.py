import os
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import YoutubeLoader
from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# -----------------------------
# Load Environment Variables
# -----------------------------

load_dotenv()

# -----------------------------
# Streamlit Page Config
# -----------------------------

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥"
)

st.title("🎥 YouTube RAG Chatbot")
st.write("Chat with any YouTube video using RAG")

# -----------------------------
# Session State Initialization
# -----------------------------

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "video_processed" not in st.session_state:
    st.session_state.video_processed = False

# -----------------------------
# Cache Embedding Model
# -----------------------------

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# -----------------------------
# Helper Function
# -----------------------------

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

# -----------------------------
# Video Input
# -----------------------------

url = st.text_input(
    "Enter YouTube URL"
)

process = st.button("Process Video")

# -----------------------------
# Process Video
# -----------------------------

if process:

    if not url:
        st.warning("Please enter a YouTube URL.")
        st.stop()

    try:

        # Load Transcript
        with st.spinner("Loading transcript..."):

            loader = YoutubeLoader.from_youtube_url(
                url,
                add_video_info=False
            )

            docs = loader.load()

        st.success("Transcript Loaded!")

        # Split Text
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(docs)

        st.success(f"Created {len(chunks)} chunks")

        # Embeddings
        with st.spinner("Loading embedding model..."):

            embeddings = get_embeddings()

        st.success("Embeddings Loaded!")

        # Vector Store
        with st.spinner("Creating vector store..."):

            vector_store = FAISS.from_documents(
                chunks,
                embeddings
            )

        st.success("Vector Store Created!")

        # Retriever
        retriever = vector_store.as_retriever(
            search_kwargs={"k": 4}
        )

        st.session_state.retriever = retriever

        st.success("Retriever Ready!")

        # Groq Model
        model = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY")
        )

        st.success("Model Loaded!")

        # Prompt Template
        prompt = ChatPromptTemplate.from_template(
            """
You are a helpful AI assistant.

Answer ONLY from the provided context.

If the answer is not present in the context, say:

"I could not find that information in the video."

Context:
{context}

Question:
{question}

Answer:
"""
        )

        # Output Parser
        parser = StrOutputParser()

        # RAG Chain
        rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | model
            | parser
        )

        # Save in Session State
        st.session_state.rag_chain = rag_chain
        st.session_state.video_processed = True

        st.success("Video Processed Successfully!")

    except Exception as e:
        st.error(f"Error: {e}")

# -----------------------------
# Question Section
# -----------------------------

if st.session_state.video_processed:

    st.divider()

    st.subheader("Ask Questions")

    question = st.text_input(
        "Ask a question about the video"
    )

    if question:

        with st.spinner("Generating answer..."):

            response = st.session_state.rag_chain.invoke(
                question
            )

        st.write("### Answer")
        st.write(response)