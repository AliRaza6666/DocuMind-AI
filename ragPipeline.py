import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils import embedding_functions
import chromadb
from PyPDF2 import PdfReader
from langchain_core.documents import Document

from io import BytesIO


import os


load_dotenv()

token = os.getenv("huggingface_api")
#initilize chroma database
client = chromadb.EphemeralClient()


#creating a collection for each session 
def get_collection(session_id):
    return client.get_or_create_collection(
        name=session_id,
        embedding_function=embedding_fn

    )

#function for adding data into a collection 
def store_in_chroma(texts,session_id):

    collection = get_collection(session_id)

    ids = [str(i) for i in range(len(texts))]
    

    collection.add(
        documents=texts,
        ids=ids
    )

# ---------------- MODELS (LOAD ONCE) ----------------
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
#loads everything before first query
embedding_fn(["warmup text"])
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    huggingfacehub_api_token=token,
    task="conversational",
    max_new_tokens=500,
    temperature=0.7,
    streaming=True
)

chat = ChatHuggingFace(llm=llm)




# =========================================================
# 1. LOAD PDF
# =========================================================
def load_pdf(pdf_bytes):
    pdf_reader = PdfReader(BytesIO(pdf_bytes))

    documents = []
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            documents.append(Document(page_content=page_text))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = splitter.split_documents(documents)
    texts = [chunk.page_content for chunk in chunks]

    return texts

# =========================================================
# 2. RETRIEVE CONTEXT
# =========================================================
#we will update retreive context to get context from chroma db 
# def retrieve_context(query: str, top_k: int = 3, threshold: float = 0.3):

#     query_vector = embeddings.embed_query(query)

#     similarities = cosine_similarity(
#         [query_vector],
#         vectors
#     )[0]

#     best_score = np.max(similarities)

#     # if not relevant enough
#     if best_score < threshold:
#         return None, best_score

#     best_indices = np.argsort(similarities)[-top_k:]
#     context = "\n\n".join([texts[i] for i in best_indices])

#     return context, best_score
def retrieve_context(query, session_id, top_k=3):

    collection = get_collection(session_id)

    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    return "\n\n".join(results["documents"][0])


# =========================================================
# 3. BUILD PROMPT (WITH MEMORY)
# =========================================================
def build_prompt(query: str, context: str, history=None):

    history_text = ""

    if history:
        history_text = "\n".join(
            [f"{msg['role']}: {msg['content']}" for msg in history]
        )

    prompt = f"""
You are a helpful AI assistant.

You MUST use:
- conversation history
- document context

If the context is not enough, than check for conversation history and use it to reason. If you still don't have enough information, say:
"Sorry, I don't have enough information in the document."

-------------------------
Conversation History:
{history_text}

-------------------------
Document Context:
{context}

-------------------------
User Question:
{query}

Always answer in a clear, structured format.
Avoid long paragraphs.

Use:
- Short sections with headings
- Bullet points where helpful
- Step-by-step explanation when needed

Keep explanations simple, readable, and well organized.
"""

    return prompt


# =========================================================
# 4. MAIN FUNCTION (USED BY STREAMLIT)
# =========================================================
def ask_pdf(query, session_id, top_k=3, history=None):

    context = retrieve_context(query, session_id, top_k)

    prompt = build_prompt(query, context, history)

    response = chat.invoke([
        ("human", prompt)
    ])

    return response.content