# RAG Knowledge Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask natural-language questions about their content. The application retrieves relevant document chunks using semantic similarity and generates context-grounded answers using Google's Gemini API.

## Live Demo

[Try RAG Knowledge Assistant](https://rag-knowledge-assistant-gcayhlrgruywoyp3yhyfqb.streamlit.app/)


## Features

- Upload and process multiple PDF documents.
- Extract text page by page using PyPDF.
- Split text into overlapping chunks while preserving page references.
- Generate text embeddings using Google's Gemini embedding model.
- Store document chunks and embeddings in SQLite.
- Retrieve the top 2 relevant chunks using cosine similarity.
- Generate answers using Gemini based only on retrieved context.
- Display source page and chunk references.
- Identify previously processed documents using SHA-256 hashing.
- Skip duplicate document processing.
- Handle questions when relevant information is not found.

## Tech Stack

- **Language:** Python
- **Frontend:** Streamlit
- **LLM:** Google Gemini API
- **Embedding Model:** gemini-embedding-2
- **Generation Model:** gemini-3.5-flash-lite
- **Database:** SQLite
- **PDF Processing:** PyPDF
- **Numerical Computation:** NumPy

## Architecture

1. **PDF Upload:** Users upload one or more PDF documents through the Streamlit interface.
2. **Text Extraction:** PyPDF extracts text from each page.
3. **Text Chunking:** Extracted text is divided into chunks of 40 words with an overlap of 10 words.
4. **Embedding Generation:** Gemini generates vector embeddings for each chunk.
5. **Storage:** SQLite stores document IDs, page numbers, chunk indexes, text and embeddings.
6. **Question Processing:** The user's question is converted into an embedding.
7. **Semantic Retrieval:** Cosine similarity identifies the two most relevant chunks.
8. **Answer Generation:** Gemini generates an answer using the retrieved context and provides source references.

## Project Structure

```text
rag-knowledge-assistant/
│
├── data/
│   └── sample.pdf
│
├── streamlit_app.py
├── sqlite_store.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kashishgupta01998/rag-knowledge-assistant.git
cd rag-knowledge-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Do not upload your `.env` file or expose your API key.

### 5. Run the application

```bash
streamlit run streamlit_app.py
```

Open the local URL provided by Streamlit in your browser.

## Usage

1. Upload your PDF documents.
2. Click **Process PDFs**.
3. Select a processed document.
4. Enter a question about its contents.
5. View the generated answer.
6. Expand **View retrieved sources** to inspect the relevant chunks.

## Deployment

Deployed using Streamlit Community Cloud.

- **Live Application:** https://rag-knowledge-assistant-gcayhlrgruywoyp3yhyfqb.streamlit.app/
- **Entry Point:** streamlit_app.py
- **Branch:** master

The Gemini API key is securely configured through Streamlit Cloud Secrets.

## Current Limitations

- Text-based PDFs are supported; scanned PDFs requiring OCR are not currently supported.
- Retrieval uses the top 2 chunks based on cosine similarity.
- Answers depend on the quality of PDF text extraction and retrieved context.
- A Gemini API key and internet connection are required.

## Future Improvements

- Add OCR support for scanned PDFs.
- Introduce similarity threshold-based retrieval.
- Improve retrieval evaluation and answer quality testing.
- Add document management and deletion features.
- Explore more advanced retrieval strategies.

## Author

**Kashish Gupta**

Computer Science postgraduate | Python | AI/ML | Generative AI | RAG
