import asyncio
from fastapi import FastAPI
from pydantic import BaseModel

from .main import build_graph

app = FastAPI(title="Agentic AI Research Assistant")


class QueryRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Agentic AI Research Assistant API is running"
    }


@app.post("/ask")
async def ask(request: QueryRequest):
    graph = await build_graph()

    result = await graph.ainvoke({
        "question": request.question,
        "answer": "",
        "evaluation": ""
    })

    return {
        "question": request.question,
        "answer": result["answer"],
        "evaluation": result["evaluation"]
    }