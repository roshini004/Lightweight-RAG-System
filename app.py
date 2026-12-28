
import streamlit as st
from rag_engine import load_documents, generate_answer

# Page configuration
st.set_page_config(
    page_title="Nexora AI Assistant",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background-color: #F5F7F6;
    }

    .main-title {
        text-align: center;
        color: #173D30;
        font-size: 32px;
        font-weight: 700;
    }

    .subtitle {
        text-align: center;
        color: #718078;
        font-size: 15px;
    }

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 12px;
    }

    .stChatInput {
        border-radius: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Load documents and embeddings only once
@st.cache_resource
def initialize_rag():
    return load_documents()

# Header
st.markdown(
    '<div class="main-title">🤖 Nexora AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your intelligent company knowledge assistant</div>',
    unsafe_allow_html=True
)

st.divider()

# Initialize RAG
try:
    chunks, chunk_vectors = initialize_rag()

    st.success(
        f"Knowledge base ready · {len(chunks)} document chunks indexed"
    )

except Exception as e:
    st.error(f"Unable to initialize RAG: {e}")
    st.stop()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    st.markdown("### Knowledge Base")
    st.write(f"Total chunks: {len(chunks)}")

    st.markdown("### AI Models")
    st.write("Embedding: nomic-embed-text")
    st.write("Chat: qwen3:4b-instruct")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Welcome message
if not st.session_state.messages:
    st.markdown("### 👋 Welcome!")
    st.write(
        "I'm your company AI assistant. "
        "Ask me anything about company policies, "
        "leave details, HR contacts and company rules."
    )

    st.markdown("### Suggested Questions")

    suggestions = [
        "What is the leave policy?",
        "What are the office timings?",
        "How can I contact HR?"
    ]

    for suggestion in suggestions:
        if st.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask your company-related question...")

# Handle suggested questions
if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")

# Process question
if question:

    # Store and display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Searching company documents and generating answer..."):

            try:
                answer = generate_answer(
                    question,
                    chunks,
                    chunk_vectors
                )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")