from ragPipeline import client

import streamlit as st
import uuid
from ragPipeline import load_pdf, ask_pdf, store_in_chroma

st.set_page_config(page_title="PDF AI Chat", layout="wide")

# ---------------- SESSION STATE ----------------
#assigning a unique session ID TO each user so we can have collection for each session in data base

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())




if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None




if "messages" not in st.session_state:
    st.session_state.messages = []



if "history" not in st.session_state:
    st.session_state.history = []




if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False





# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("📄 Document Panel")

    uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

    st.markdown("---")
    st.write("⚙️ Settings")

    top_k = st.slider("Top K chunks", 1, 10, 3)

    
   # ---------------- LOAD PDF ----------------
if uploaded_file is not None:

    if uploaded_file.name != st.session_state.current_pdf:
        try:
              client.delete_collection(st.session_state.session_id)
        except:
            pass

        
        pdf_bytes = uploaded_file.read()
        texts = load_pdf(pdf_bytes)
        

        

        st.session_state.current_pdf = uploaded_file.name
        

        store_in_chroma(
        texts,
        st.session_state.session_id
        )
        st.session_state.pdf_loaded = True

        # Clear old chat memory
        st.session_state.messages = []
        st.session_state.history = []

        st.success("PDF loaded successfully 🚀")

# ---------------- MAIN UI ----------------
st.title("💬 Chat with your PDF")

# ---------------- CHAT HISTORY UI ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# ---------------- USER INPUT ----------------
user_query = st.chat_input("Ask something about your document...")


# ---------------- MAIN FLOW ----------------
if user_query:

    if not st.session_state.pdf_loaded:
        st.warning("Please upload a PDF first 📄")
        st.stop()

    # ---------------- STORE USER MESSAGE ----------------
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.session_state.history.append({"role": "user", "content": user_query})

    with st.chat_message("user"):
        st.write(user_query)

    # ---------------- GET LAST 3 HISTORY ----------------
    memory = st.session_state.history[-3:]

    # ---------------- GET ANSWER FROM RAG ----------------
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):

            answer = ask_pdf(
                query=user_query,
                session_id=st.session_state.session_id,
                top_k=top_k,
                history=memory
            )

            st.write(answer)

    # ---------------- STORE ASSISTANT RESPONSE ----------------
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.history.append({"role": "assistant", "content": answer})