# college-chatbot-piet-
AI-powered PIET College Information Chatbot built using Python, Streamlit, LangChain, FAISS, Hugging Face Embeddings, and Groq LLM. Uses RAG architecture to retrieve relevant information from college websites and PDF documents, providing accurate, context-based answers to student queries.
# PIET College Information Chatbot

The PIET College Information Chatbot is an AI-powered web application developed to provide students, faculty, and visitors with quick and reliable information about Panipat Institute of Engineering and Technology (PIET). The main objective of this project is to simplify access to college-related information by allowing users to interact with an intelligent chatbot instead of manually searching through multiple web pages and documents.

The chatbot is developed using **Python and Streamlit** for the backend logic and interactive user interface. It follows the **Retrieval-Augmented Generation (RAG)** architecture, which combines information retrieval with Large Language Models (LLMs) to generate relevant and context-based answers.

The system collects information from the official PIET website and college-related PDF documents. The collected data is processed using LangChain document loaders and text splitters, which divide large documents into smaller chunks for efficient retrieval. These text chunks are converted into numerical vector representations using **Hugging Face Sentence Transformer embeddings** and stored in the **FAISS vector database**.

When a user submits a question, the system performs semantic similarity search to retrieve the most relevant information from the vector database. The retrieved context is then passed to the **Groq Large Language Model (LLM)** through LangChain to generate a natural language response. The chatbot is designed to answer questions based on the available college information and avoid generating unsupported responses. If the required information is unavailable, it provides an appropriate fallback response.

### Key Features
- AI-powered college information assistance.
- RAG-based question-answering architecture.
- Data collection from official college websites and PDF documents.
- Semantic search using Hugging Face embeddings.
- FAISS vector database for efficient information retrieval.
- Groq LLM integration for intelligent response generation.
- Source references for improved transparency.
- Interactive and user-friendly Streamlit interface.
- Context-aware responses to student queries.

### Technologies Used
Python, Streamlit, LangChain, FAISS, Hugging Face Sentence Transformers, Groq API, PyPDF, and Web Scraping.

This project demonstrates the practical application of Generative AI, Natural Language Processing, semantic search, and information retrieval to solve a real-world problem in the education sector.

<img width="1465" height="800" alt="image" src="https://github.com/user-attachments/assets/3863e36a-0906-49ac-acb4-6435949d055c" />
