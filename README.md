I built and put online a Python RAG Assistant with hybrid search  🐍

Live App: https://python-rag-awais2026.streamlit.app
GitHub: https://github.com/awaiskhn223-dot/python-rag-assistant

This app answers Python questions from my own data file. It shows sources with every answer. If the answer is not in my data, it says "I don't know". It does not make fake answers.

How it works:
- It uses hybrid search. This means it searches in two ways at the same time: one search understands the meaning of the question, and the other search finds exact words
- It mixes both search results and picks the best ones
- It checks if the search result is good or not
- If it is not good, it tries again with a better question
- Then it gives the final answer with sources

Try this: "How do I merge two dictionaries?"
Try this: "What is capital of Pakistan?" It will say I don't know. This is correct.

I put the app online using Streamlit Cloud and GitHub. My secret API key is not in GitHub, it is saved safely in Streamlit. Every time the app starts, it makes the database again from my Python data file.

#RAG #LangGraph #Python #LLM #HybridSearch