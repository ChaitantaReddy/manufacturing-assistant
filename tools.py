"""Tools the agent can call. All data here is fictional."""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).parent
CHUNKS = [{"source": p.name, "text": p.read_text(encoding="utf-8")} for p in sorted((ROOT / "docs").glob("*.md"))]
VECTORIZER = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
MATRIX = VECTORIZER.fit_transform(c["text"] for c in CHUNKS)

def search_instructions(query: str) -> list:
    """Return the two most relevant work instructions."""
    scores = cosine_similarity(VECTORIZER.transform([query]), MATRIX)[0]
    best = scores.argsort()[::-1][:2]
    return [{**CHUNKS[i], "score": round(float(scores[i]), 3)} for i in best if scores[i] > 0]

def list_nonconformances(station: str = "", status: str = "") -> list:
    """Filter nonconformance records by station and/or status (open or closed)."""
    df = pd.read_csv(ROOT / "nonconformances.csv")
    if station:
        df = df[df.station.str.lower() == station.lower()]
    if status:
        df = df[df.status.str.lower() == status.lower()]
    return df.to_dict("records")

TOOLS = {"search_instructions": search_instructions, "list_nonconformances": list_nonconformances}

def _schema(name, props, required):
    return {"type": "function", "function": {"name": name, "description": TOOLS[name].__doc__,
            "parameters": {"type": "object", "properties": {p: {"type": "string"} for p in props},
                           "required": required}}}

SCHEMAS = [_schema("search_instructions", ["query"], ["query"]),
           _schema("list_nonconformances", ["station", "status"], [])]
