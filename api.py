import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import ask
from tools import list_nonconformances, search_instructions

app = FastAPI(title="Manufacturing Engineering Assistant")

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/search")
def search(q: str):
    return search_instructions(q)

@app.get("/nonconformances")
def nonconformances(station: str = "", status: str = ""):
    return list_nonconformances(station, status)

@app.post("/ask")
def ask_agent(body: Question):
    try:
        return ask(body.question)
    except requests.RequestException as error:
        raise HTTPException(503, f"LLM not reachable. Is Ollama running? {error}")
