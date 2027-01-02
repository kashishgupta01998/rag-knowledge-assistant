import streamlit as st
import hashlib
import os
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from sqlite_store import (
    create_table,
    store_chunks,
    search_chunks,
    document_exists
)

st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="📚"
)

st.title("RAG Knowledge Assistant")
st.write("Upload your PDFs and ask questions about their content.")

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

load_dotenv()

try:
    api_key = st.secrets.get("GEMINI_API_KEY")
except (KeyError, FileNotFoundError):
    api_key = None

api_key = api_key or os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY not found. Please check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

create_table()

def create_chunks(pages, chunk_size=40, overlap=10):
    chunks = []

    for page_number, text in pages:
        words = text.split()
        start = 0
        chunk_index = 1

        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "page_number": page_number,
                "chunk_index": chunk_index,
                "chunk_text": chunk_text
            })

            start += chunk_size - overlap
            chunk_index += 1

    return chunks

if uploaded_files:
    st.write("Uploaded documents:")
    process_button = st.button("Process PDFs")

    if process_button:
        processed_count = 0
        skipped_count = 0
        for uploaded_file in uploaded_files:
            st.write(uploaded_file.name)

            pdf_bytes = uploaded_file.getvalue()
            document_id = hashlib.sha256(pdf_bytes).hexdigest()

            if document_exists(document_id):
                st.info(
                    f"{uploaded_file.name} is already processed. Skipping."
                )
                skipped_count += 1
                continue

            reader = PdfReader(uploaded_file)

            pages = []

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text()

                if text:
                    pages.append((page_number, text))

            if not pages:
                st.warning(f"No readable text found in {uploaded_file.name}")
                continue
            chunks = create_chunks(pages)
            embeddings = []

            for chunk in chunks:
                result = client.models.embed_content(
                model="gemini-embedding-2",
                contents=chunk["chunk_text"]
                )

                embeddings.append(result.embeddings[0])
            store_chunks(document_id, chunks, embeddings)
            processed_count += 1
            st.success(f"Successfully stored {len(chunks)} chunks in SQLite!")
        st.success(
            f"Processing complete! New PDFs: {processed_count}, "
            f"Already processed: {skipped_count}"
        )
    document_options = {
        uploaded_file.name: hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()
        for uploaded_file in uploaded_files
    }

    selected_file = st.selectbox(
        "Choose a PDF to ask questions about:",
        list(document_options.keys())
    )

    selected_document_id = document_options[selected_file]

    question = st.text_input(
        "Ask a question about your selected PDF:"
    )

    if question:
        st.write("Your question:", question)

        query_result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=question
    )

        query_embedding = query_result.embeddings[0].values

        st.success("Question embedding generated!")

        results = search_chunks(
            query_embedding,
            selected_document_id,
            top_k=2
        )

        st.write("Relevant chunks retrieved:", len(results))

        if not results:
            st.warning("No relevant information found in the selected PDF.")
            st.stop()

        with st.expander("View retrieved sources"):
            for result in results:
                similarity, page_number, chunk_index, chunk_text = result

                st.write(f"Page: {page_number}")
                st.write(f"Chunk: {chunk_index}")
                st.write(f"Similarity: {similarity:.4f}")
                st.write(chunk_text)
                st.divider()

        context = ""

        for result in results:
            similarity, page_number, chunk_index, chunk_text = result

            context += (
                f"\n[Page {page_number}, Chunk {chunk_index}]\n"
                f"{chunk_text}\n"
            )

        prompt = f"""
        You are a helpful PDF question-answering assistant.

        Answer the user's question using ONLY the context below.

        Rules:
        1. Do not invent or assume information.
        2. If the answer is not present in the context,
           say that the information was not found in the PDF.
        3. Cite the source page and chunk for factual answers.

        Context:
        {context}

        Question:
        {question}
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        st.subheader("Answer")
        st.write(response.text)