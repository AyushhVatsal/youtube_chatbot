import os
from urllib.parse import parse_qs, urlparse
import streamlit as st

import warnings
warnings.filterwarnings("ignore") 

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document

def extract_video_id(url: str) -> str:
    """
    Extracts the video ID from different YouTube URL formats.

    Supported:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/shorts/VIDEO_ID
    - https://www.youtube.com/live/VIDEO_ID
    - VIDEO_ID
    """

    parsed = urlparse(url)

    # youtu.be/<video_id>
    if parsed.netloc == "youtu.be":
        return parsed.path.lstrip("/")

    # youtube.com/watch?v=<video_id>
    if parsed.path == "/watch":
        return parse_qs(parsed.query).get("v", [""])[0]

    # youtube.com/shorts/<video_id>
    if parsed.path.startswith("/shorts/"):
        return parsed.path.split("/")[2]

    # youtube.com/live/<video_id>
    if parsed.path.startswith("/live/"):
        return parsed.path.split("/")[2]

    # If only the video ID is provided
    return url
    
def load_transcript_with_timestamps(url: str):
    video_id = extract_video_id(url)

    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id)

    docs = []

    current_text = ""
    start_time = None
    end_time = None

    CHUNK_SIZE = 1000

    for segment in transcript:

        if start_time is None:
            start_time = segment.start

        current_text += segment.text + " "
        end_time = segment.start + segment.duration

        if len(current_text) >= CHUNK_SIZE:

            docs.append(
                Document(
                    page_content=current_text.strip(),
                    metadata={
                        "source": video_id,
                        "start": start_time,
                        "end": end_time,
                    },
                )
            )

            current_text = ""
            start_time = None
            end_time = None

    # Remaining text
    if current_text:

        docs.append(
            Document(
                page_content=current_text.strip(),
                metadata={
                    "source": video_id,
                    "start": start_time,
                    "end": end_time,
                },
            )
        )

    return docs


from dotenv import load_dotenv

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

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:

    st.header("Options")

    if st.button("🗑️ New Chat"):

        st.session_state.chat_history = []
        st.session_state.retriever = None
        st.session_state.rag_chain = None
        st.session_state.video_processed = False

        st.rerun()
    
    k = st.sidebar.slider(
    "Number of Retrieved Chunks",
    min_value=2,
    max_value=8,
    value=4
    )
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
            docs = load_transcript_with_timestamps(url)

        st.success("Transcript Loaded!")

        chunks = docs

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
            search_kwargs={"k": k}
        )

        st.session_state.retriever = retriever

        st.success("Retriever Ready!")

        # Groq Model
        model = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.2
        )

        st.success("Model Loaded!")

        # Prompt Template
        prompt = ChatPromptTemplate.from_template("""
        You are an expert AI tutor.

        Use the provided context to answer the user's question.

        Do NOT copy the transcript verbatim.

        Instead:
        - Explain the concepts clearly.
        - Summarize information where appropriate.
        - Combine information from multiple context chunks if needed.
        - Use your own words while staying faithful to the provided context.
        - If the context does not contain the answer, say:
        "I could not find this information in the video."

        Context:
        {context}

        Question:
        {question}

        Helpful Answer:
        """)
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

    # display chat history properly
    for msg in st.session_state.chat_history:
        st.chat_message(msg["role"]).write(msg["content"])

    question = st.chat_input(
        "Ask a question about the video"
    )

    if question:

        st.chat_message("user").write(question)

        with st.spinner("Generating answer..."):

            response = st.session_state.rag_chain.invoke(
                question
            )
        
        st.chat_message("assistant").markdown(response)

        with st.expander("📚 View Sources"):

            docs = st.session_state.retriever.invoke(question)

            for i, doc in enumerate(docs):

                start = int(doc.metadata.get("start", 0))
                end = int(doc.metadata.get("end", start))

                video_id = doc.metadata.get("source", "")

                # Convert start time
                start_minutes = start // 60
                start_seconds = start % 60

                # Convert end time
                end_minutes = end // 60
                end_seconds = end % 60

                timestamp = (
                    f"{start_minutes:02d}:{start_seconds:02d}"
                    f" - "
                    f"{end_minutes:02d}:{end_seconds:02d}"
                )

                youtube_link = (
                    f"https://www.youtube.com/watch?v={video_id}&t={start}s"
                )

                st.markdown(
                    f"### Source {i+1}"
                )

                st.markdown(
                    f"**⏱️ Time:** [{timestamp}]({youtube_link})"
                )

                st.write(doc.page_content)

                st.divider()
                
        st.session_state.chat_history.append({"role": "user", "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": response})