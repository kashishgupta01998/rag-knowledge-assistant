from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
import os
from google.genai import types
import hashlib
import re
from sqlite_store import create_table, store_chunks, search_chunks

create_table()
print("SQLite table created successfully!")

print("LATEST VERSION OF APP.PY IS RUNNING")

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

pdf_path = "data/sample.pdf"

with open(pdf_path, "rb") as pdf_file:
    pdf_bytes = pdf_file.read()

document_id = hashlib.sha256(pdf_bytes).hexdigest()

reader = PdfReader(pdf_path)

pages = []

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    if text:
        pages.append((page_number, text))

print("Total pages extracted:", len(pages))

for page_number, text in pages:
    print(f"\n--- Page {page_number} ---")
    print(text)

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

chunks = create_chunks(pages, chunk_size=40, overlap=10)

print("Total chunks:", len(chunks))

for chunk in chunks:
    print(chunk)

contents = [
    types.Content(
        parts=[types.Part.from_text(text=chunk["chunk_text"])]
    )
    for chunk in chunks
]

result = client.models.embed_content(
    model="gemini-embedding-2",
    contents=contents
)

embeddings = result.embeddings

store_chunks(document_id, chunks, embeddings)
print("Chunks stored successfully in SQLite!")

print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0].values))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {i} ---")
    print(chunk)

# question = "What are the office working hours?"
question = input("Ask your question about the PDF: ")

query_result = client.models.embed_content(
    model="gemini-embedding-2",
    contents=[
        types.Content(parts=[types.Part.from_text(text=question)])
    ]
)

query_embedding = query_result.embeddings[0].values
search_results = search_chunks(
    query_embedding,
    document_id,
    top_k=3
)

valid_sources = []

for score, page_number, chunk_index, chunk_text in search_results:
    source = f"[Source: {document_id}, Page: {page_number}, Chunk: {chunk_index}]"
    valid_sources.append(source)

print("\nValid sources:")
for source in valid_sources:
    print(source)

context = ""

for score, page_number, chunk_index, chunk_text in search_results:
    source = f"[Source: {document_id}, Page: {page_number}, Chunk: {chunk_index}]"

    context += f"{source}\n{chunk_text}\n\n"

print("\nFinal context:")
print(context)

prompt = f"""
Answer the user's question using only the context below.

Instructions:
1. Use only information available in the context.
2. Cite the source label for every factual answer.
3. Copy source labels exactly as provided.
4. Never invent page numbers or chunk numbers.
5. If the answer is unavailable, clearly say so.

Context:
{context}

Question:
{question}

Provide a concise answer with its source.
"""
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

print("\nFinal Answer:")
print(response.text)

citations = re.findall(r"\[Source: [^\]]+\]", response.text)

invalid_citations = [
    citation for citation in citations
    if citation not in valid_sources
]

if citations and not invalid_citations:
    print("\nCitation validation: PASSED")
else:
    print("\nCitation validation: FAILED")
    print("Invalid or missing citations:", invalid_citations)