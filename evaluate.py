import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

VECTORSTORE_PATH = "vectorstore"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

questions = [
    "What courses are offered at PIET?",
    "What are the elective courses?",
    "What is the admission process for Ph.D.?",
    "What is the eligibility criteria for Ph.D. admission?",
    "What are the screening criteria for Ph.D. admission?",
    "What are the selection criteria for Ph.D. admission?",
    "What is the annual hostel fee at PIET?",
    "What are the hostel charges for a two-sharing room?",
    "Are mess charges included in hostel charges?",
    "What are the short-stay hostel charges for Ph.D. scholars?",
    "What is the rebate provided to regular Ph.D. scholars?",
    "What is the procedure for Ph.D. interview?",
    "What are the elective courses in PC-CSA-103?",
    "Who won the FIFA World Cup in 2022?",
    "What is the capital of France?"
]

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print("\n===== PIET CHATBOT EVALUATION =====\n")

for i, question in enumerate(questions, start=1):

    results = vectorstore.similarity_search_with_score(
        question,
        k=8,
        filter={"doc_type": "pdf"}
    )

    print(f"{i}. {question}")

    if results:
     best_score = results[0][1]

    print(f"   Best retrieval score: {best_score:.4f}")
    print(f"   Retrieved chunks: {len(results)}")

    for rank, (doc, score) in enumerate(results, start=1):
        page = doc.metadata.get("page", "Unknown")
        chunk_id = doc.metadata.get("chunk_id", "Unknown")

        print(
            f"      Rank {rank}: "
            f"Page={page}, "
            f"Chunk={chunk_id}, "
            f"Score={score:.4f}"
        )

else:
    print("   No documents retrieved.")

    print()