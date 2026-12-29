import os
import json
import hashlib

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# -----------------------------
# Configuration
# -----------------------------

PDF_PATH = "data/college_info.pdf"
VECTORSTORE_PATH = "vectorstore"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

os.makedirs(VECTORSTORE_PATH, exist_ok=True)


# -----------------------------
# Get PDF file hash
# -----------------------------

def get_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        while True:
            data = f.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# -----------------------------
# Ingestion
# -----------------------------

def ingest():

    # Check PDF
    if not os.path.exists(PDF_PATH):
        print(f"ERROR: PDF not found: {PDF_PATH}")
        return

    # -----------------------------
    # Check existing vector store
    # -----------------------------

    manifest_path = os.path.join(
        VECTORSTORE_PATH,
        "manifest.json"
    )

    current_hash = get_file_hash(PDF_PATH)

    if os.path.exists(manifest_path):

        with open(manifest_path, "r") as f:
            old_manifest = json.load(f)

        if (
            old_manifest.get("file_hash") == current_hash
            and old_manifest.get("chunk_size") == CHUNK_SIZE
            and old_manifest.get("chunk_overlap") == CHUNK_OVERLAP
            and old_manifest.get("embedding_model") == EMBEDDING_MODEL
        ):
            print("Vector store is already up to date.")
            print("No ingestion required.")
            return

    print("Loading PDF...")

    # Load PDF
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    for doc in documents:
       doc.metadata["doc_type"] = "pdf"

    print(f"Loaded {len(documents)} pages.")

    # -----------------------------
    # Split into chunks
    # -----------------------------

    print("Splitting document...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
       chunk.metadata["chunk_id"] = i

    print(f"Created {len(chunks)} chunks.")

    # -----------------------------
    # Add metadata
    # -----------------------------

    for index, chunk in enumerate(chunks):

        chunk.metadata["source"] = "college_info.pdf"
        chunk.metadata["chunk_id"] = index

        if "page" in chunk.metadata:
            chunk.metadata["page"] += 1

    # -----------------------------
    # Create embeddings
    # -----------------------------

    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Embedding dimension: 384")

    # -----------------------------
    # Create FAISS
    # -----------------------------

    print("Creating FAISS vector store...")

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )
    print("Number of chunks:", len(chunks))
    print("Number of vectors:", vectorstore.index.ntotal)

    # -----------------------------
    # Save FAISS
    # -----------------------------

    vectorstore.save_local(VECTORSTORE_PATH)

    # -----------------------------
    # Save manifest
    # -----------------------------

    manifest = {
        "file": PDF_PATH,
        "file_hash": get_file_hash(PDF_PATH),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_model": EMBEDDING_MODEL,
        "number_of_pages": len(documents),
        "number_of_chunks": len(chunks)
    }

    with open(
        os.path.join(VECTORSTORE_PATH, "manifest.json"),
        "w"
    ) as f:
        json.dump(manifest, f, indent=4)

    print()
    print("================================")
    print("INGESTION COMPLETE")
    print("================================")
    print(f"Pages  : {len(documents)}")
    print(f"Chunks : {len(chunks)}")
    print("Vector store saved in: vectorstore/")
    print("================================")


# -----------------------------
# Run
# -----------------------------

if __name__ == "__main__":
    ingest()