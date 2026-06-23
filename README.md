# DocuMind AI

This is a Streamlit app that lets you upload a PDF and ask questions about it using a retrieval-augmented generation flow.

## What it does

- Upload a PDF in the sidebar
- Read the PDF with `PyPDF2`
- Split the text into chunks with LangChain
- Store the chunks in a Chroma collection per session
- Retrieve the most relevant chunks when you ask a question
- Send the question, retrieved context, and recent chat history to a Hugging Face LLM

## Tech Stack

- Streamlit
- PyPDF2
- LangChain
- ChromaDB
- Hugging Face models

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your Hugging Face token in `.env`:

```env
huggingface_api=your_token_here
```

## Run the app

From the `pdfQna` folder, start Streamlit:

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to Streamlit Community Cloud and connect the repo.
3. Set the main file path to `app.py`.
4. Add your Hugging Face token as a secret named `huggingface_api`.
5. Deploy the app.

### Important deployment notes

- Do not rely on the local `.env` file in production. Use Streamlit secrets instead.
- The app currently uses `chromadb.EphemeralClient()`, so uploaded document indexes are temporary and reset when the app restarts.
- If you want persistent storage later, switch Chroma to a persistent client or another vector database.

## Project Files

- `app.py` - Streamlit UI and session handling
- `ragPipeline.py` - PDF loading, chunking, retrieval, and LLM calls
- `requirements.txt` - Python dependencies

## Notes

- The app uses a separate Chroma collection for each Streamlit session.
- Uploaded PDFs are processed in memory, so the app does not need to keep a permanent temporary file.
- The current code is for learning and experimentation, so some parts can be simplified later.