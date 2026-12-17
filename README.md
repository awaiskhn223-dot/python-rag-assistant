I built and put online a Python RAG Assistant with hybrid search  🐍

Live App: https://python-rag-awais2026.streamlit.app
GitHub: https://github.com/awaiskhn223-dot/python-rag-assistant

This app answers Python questions from my own data file. It shows sources with every answer. If the answer is not in my data, it says "I don't know". It does not make fake answers.

Tech used:
- Hybrid search: Chroma vector search + BM25 keyword search
- RRF to mix both results
- Cross-encoder reranker to pick best results
- LangGraph agent: check result, rewrite question, answer or refuse
- Groq LLM: openai/gpt-oss-20b
- RAGAS score: Faithfulness 0.936, Context Precision 0.954, Context Recall 1.0


Try this: "How do I merge two dictionaries?"
Try this: "What is capital of Pakistan?" It will say I don't know. This is correct.

I put the app online using Streamlit Cloud and GitHub. My secret API key is not in GitHub, it is saved safely in Streamlit. Every time the app starts, it makes the database again from my Python data file.

#RAG #LangGraph #Python #LLM #HybridSearch