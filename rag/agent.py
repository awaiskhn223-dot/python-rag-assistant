"""LangGraph agent: retrieve → grade → rewrite → generate → refuse."""
import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

from rag.retriever import hybrid_search

load_dotenv()   # local dev only; no-op on HF Spaces

# ── LLM ──
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
    temperature=0,
)

# ── State ──
class State(TypedDict):
    question: str
    chunks: list
    grade: str
    retry_count: int
    answer: str

MAX_RETRIES = 2

def route_after_grade(state):
    if state["grade"] == "YES":
        return "generate"
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite"
    return "refuse"


# ── Nodes ──
def retrieve_node(state):
    state["chunks"] = hybrid_search(state["question"], top_k=5)
    return state


def grade_node(state):
    if not state["chunks"]:
        return {**state, "grade": "NO"}
    context = "\n\n".join(
        f"[{i+1}] {c['text']}" for i, c in enumerate(state["chunks"])
    )
    prompt = (
        "Do these chunks contain the information needed to answer the question?\n"
        "Reply exactly YES or NO.\n\n"
        f"Question: {state['question']}\n\nChunks:\n{context}"
    )
    verdict = llm.invoke(prompt).content.strip().upper()
    return {**state, "grade": "YES" if verdict.startswith("YES") else "NO"}


def rewrite_node(state):
    prompt = (
        "Rewrite the question below to improve document retrieval. "
        "Use different wording or synonyms. "
        "Reply with ONLY the rewritten question.\n\n"
        f"Question: {state['question']}"
    )
    new_q = llm.invoke(prompt).content.strip() or state["question"]
    return {**state, "question": new_q, "retry_count": state["retry_count"] + 1}


def generate_node(state):
    context = ""
    for c in state["chunks"]:
        context += f"[Source: {c['id']}] {c['text']}\n\n"
    prompt = (
        "Answer the question using ONLY the chunks below. "
        "Do not use outside knowledge.\n\n"
        "Rules:\n"
        "1. Cite sources as [Source: <id>] after each claim.\n"
        "2. If the chunks do NOT contain the answer, reply exactly:\n"
        "   I don't know. I couldn't find this in the documentation.\n"
        "3. Do not invent information.\n\n"
        f"Question: {state['question']}\n\nChunks:\n{context}"
    )
    answer = llm.invoke(prompt).content.strip()
    if not answer:
        answer = "I don't know. I couldn't find this in the documentation."
    return {**state, "answer": answer}


def refuse_node(state):
    return {**state, "answer": "I don't know. I couldn't find this in the documentation."}


# ── LangGraph wiring ──
g = StateGraph(State)
g.add_node("retrieve", retrieve_node)
g.add_node("grade", grade_node)
g.add_node("rewrite", rewrite_node)
g.add_node("generate", generate_node)
g.add_node("refuse", refuse_node)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "grade")
g.add_conditional_edges(
    "grade",
    route_after_grade,
    {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"},
)
g.add_edge("rewrite", "retrieve")
g.add_edge("generate", END)
g.add_edge("refuse", END)

agent = g.compile()