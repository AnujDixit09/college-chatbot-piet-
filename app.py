# Professional College Info Chatbot (Streamlit)
# Replace your existing app.py with this file.
# NOTE: Requires:
#   pip install streamlit python-dotenv langchain-community
#   langchain-text-splitters langchain-huggingface
#   langchain-groq faiss-cpu sentence-transformers
# Files:
#   college_info.pdf
#   logo.png (optional)
#   .env with GROQ_API_KEY=...

import os, time
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


COLLEGE_LINKS={
"🏠Home":"https://www.piet.co.in/",
"🏫About":"https://www.piet.co.in/about",
"🎓Programs":"https://www.piet.co.in/program",
"📕Admission":"https://www.piet.co.in/admission",
"💼Placements":"https://www.piet.co.in/placements",
"📞Contact":"https://www.piet.co.in/contact",
"🙎‍♂️leadership":"https://www.piet.co.in/leadership",
"✉️life@piet":"https://www.piet.co.in/life@piet",
"🤖CSE(ai&ds)":"https://www.piet.co.in/department/computer-science-engineering-ai-ds"
}

EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
LLM_MODEL="llama-3.1-8b-instant"

st.set_page_config(
    page_title="PIET AI Assistant",
    page_icon="logo.png",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
.stApp {
    background: #f5f7fb;
}

.block-container {
    padding-top: 1.5rem;
}

div[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 0.6rem;
}

/* Force chat text color */
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] span,
div[data-testid="stChatMessage"] li {
    color: #000000 !important;
}
</style>
""", unsafe_allow_html=True)
load_dotenv()

@st.cache_resource
def build():

    key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")

    if not key:
        st.error("Missing GROQ_API_KEY")
        st.stop()

    os.environ["GROQ_API_KEY"] = key

    # Load existing FAISS vector store
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 8,
        "fetch_k": 30,
        "filter": {
            "doc_type": "pdf"
        }
    }
)

    # Create LLM
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0
    )

    return retriever, vectorstore, llm

retriever, vectorstore, llm = build()
with st.sidebar:
    st.image("logo.png", use_container_width=True)
    st.title("ASK Shimmy!!!")
    st.markdown("🔗 Quick Links")
    for n,u in COLLEGE_LINKS.items():
        st.markdown(f"- [{n}]({u})")
    st.divider()
    st.markdown("### FAQ")
    st.write("• Admissions\n• Placements\n• Hostel\n• Courses\n• Scholarships")
    if st.button("🗑 Clear Chat"):
        st.session_state.messages=[]; st.rerun()

    st.divider()

    chat = "\n\n".join(
        f"{m['role']}: {m['content']}"
        for m in st.session_state.get("messages", [])
    )

    st.download_button(
        "⬇ Download Chat",
        data=chat,
        file_name="chat_history.txt",
        mime="text/plain"
    )

left, right = st.columns([1,5])

with left:
    st.image("logo.png", use_container_width=True)

with right:
    st.title("PIET AI Assistant")
    st.caption("Ask anything about admissions, courses, placements and campus.")

if "messages" not in st.session_state: st.session_state.messages=[]

if not st.session_state.messages:
    st.info("👋 Welcome! Try one of the suggested questions below.")
    c1,c2,c3,c4=st.columns(4)
    presets=["📕What courses are offered?","🎓Explain admission process.","💼Tell me about placements.","🛏️Hostel facilities"]
    chosen=None
    for col,p in zip([c1,c2,c3,c4],presets):
        if col.button(p): chosen=p
else:
    chosen=None

for m in st.session_state.messages:

    avatar = "logo.png" if m["role"] == "assistant" else "👨‍🎓"

    with st.chat_message(m["role"], avatar=avatar):
        st.markdown(m["content"])

question=chosen or st.chat_input("Ask about PIET...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user", avatar="👨‍🎓"):
        st.markdown(question)

    start = time.time()

    results = vectorstore.similarity_search_with_score(
        question,
        k=12,
        filter={"doc_type": "pdf"}
    )

    RELEVANCE_THRESHOLD = 0.70

    docs = [
        doc for doc, score in results
        if score <= RELEVANCE_THRESHOLD
    ]

    # Check whether documents were retrieved
    if not docs:

        ans = "Information not available."

        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(ans)

    else:

        context = "\n\n".join(
            d.page_content for d in docs
        )

        prompt = f"""You are the official PIET AI assistant.

Answer ONLY using the provided context.

Rules:
- Do not use outside knowledge.
- Do not make up information.
- If the answer is not present in the context, reply exactly:
Information not available.
- Use bullets when appropriate.

Context:
{context}

Question:
{question}

Answer:
"""

        with st.chat_message("assistant", avatar="🤖"):

            with st.spinner("Searching official information..."):
                ans = llm.invoke(prompt).content

            st.markdown(ans)

            st.caption(
                f"⏱ {time.time() - start:.2f} sec"
            )

            with st.expander("Sources"):

                for d in docs:

                    source = d.metadata.get(
                        "source",
                        "Unknown"
                    )

                    page = d.metadata.get(
                        "page",
                        "Unknown"
                    )

                    chunk_id = d.metadata.get(
                        "chunk_id",
                        "Unknown"
                    )

                    st.write(
                        f"📄 Source: {source} | "
                        f"Page: {page} | "
                        f"Chunk: {chunk_id}"
                    )

            q = question.lower()

            if "admission" in q:
               st.markdown("🔗 Official Admission Page")
               st.markdown("https://www.piet.co.in/admission")

            elif "placement" in q:
               st.markdown("🔗 Official Placement Page")
               st.markdown("https://www.piet.co.in/placements")

            elif "program" in q or "course" in q:
               st.markdown("🔗 Official Programs Page")
               st.markdown("https://www.piet.co.in/program")

        st.session_state.messages.append(
        {
            "role": "assistant",
            "content": ans
        }
    )