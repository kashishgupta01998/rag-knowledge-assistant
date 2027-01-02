import sqlite3
import json
import numpy as np
import os

DB_PATH = "data/rag_knowledge.db"

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    return connection
def create_table():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT,
            page_number INTEGER,
            chunk_index INTEGER,
            chunk_text TEXT,
            embedding TEXT
        )
    """)

    cursor.execute("PRAGMA table_info(document_chunks)")
    columns = [row[1] for row in cursor.fetchall()]

    if "page_number" not in columns:
        cursor.execute(
            "ALTER TABLE document_chunks ADD COLUMN page_number INTEGER"
        )

    if "chunk_index" not in columns:
        cursor.execute(
            "ALTER TABLE document_chunks ADD COLUMN chunk_index INTEGER"
        )

    connection.commit()
    connection.close()

def store_chunks(document_id, chunks, embeddings):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        "DELETE FROM document_chunks WHERE document_id = ?",
        (document_id,)
    )

    for i, chunk in enumerate(chunks):
        embedding_json = json.dumps(embeddings[i].values)

        cursor.execute("""
            INSERT INTO document_chunks
            (document_id, page_number, chunk_index, chunk_text, embedding)
            VALUES (?, ?, ?, ?, ?)
        """, (
            document_id,
            chunk["page_number"],
            chunk["chunk_index"],
            chunk["chunk_text"],
            embedding_json
        ))

    connection.commit()
    connection.close()

def search_chunks(query_embedding, document_id, top_k=3):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
    """
    SELECT page_number, chunk_index, chunk_text, embedding
    FROM document_chunks
    WHERE document_id = ?
    """,
    (document_id,)
)
    rows = cursor.fetchall()

    results = []

    for row in rows:
        page_number = row[0]
        chunk_index = row[1]
        chunk_text = row[2]
        stored_embedding = json.loads(row[3])
        stored_vector = np.array(stored_embedding)
        query_vector = np.array(query_embedding)

        similarity = np.dot(query_vector, stored_vector) / (
            np.linalg.norm(query_vector) * np.linalg.norm(stored_vector)
        )
        results.append((
    similarity,
    page_number,
    chunk_index,
    chunk_text
))
    results.sort(key=lambda item: item[0], reverse=True)
    top_results = results[:top_k]
    connection.close()

    return top_results

def check_database():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT document_id, page_number,
               chunk_index, chunk_text, embedding
        FROM document_chunks
    """)

    rows = cursor.fetchall()
    connection.close()

    return rows

def count_chunks_by_document():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT document_id, COUNT(*)
        FROM document_chunks
        GROUP BY document_id
    """)

    rows = cursor.fetchall()
    connection.close()

    return rows

def count_document_chunks(document_id):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM document_chunks WHERE document_id = ?",
        (document_id,)
    )

    count = cursor.fetchone()[0]
    connection.close()

    return count

def document_exists(document_id):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM document_chunks WHERE document_id = ?",
        (document_id,)
    )

    count = cursor.fetchone()[0]
    connection.close()

    return count > 0