"""Tool-calling agent: the LLM decides which tools to use, then answers from their results."""
import json
import os
import requests
from tools import SCHEMAS, TOOLS

URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
SYSTEM = ("You help manufacturing engineers. Always use the tools to get facts. "
          "Answer briefly, name the source file or record id, and say if the data has no answer.")

def ollama_chat(messages):
    r = requests.post(URL, json={"model": MODEL, "messages": messages, "tools": SCHEMAS,
                                 "stream": False}, timeout=180)
    r.raise_for_status()
    return r.json()["message"]

def ask(question, chat=ollama_chat, max_steps=4):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    used = []
    for _ in range(max_steps):
        reply = chat(messages)
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            return {"answer": reply.get("content", ""), "tools_used": used}
        for call in calls:
            name, args = call["function"]["name"], call["function"].get("arguments", {})
            try:
                result = TOOLS[name](**args)
                used.append(name)
            except Exception as error:  # bad tool name or arguments from the model
                result = {"error": str(error)}
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    return {"answer": "Stopped: too many tool steps.", "tools_used": used}

if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        print(ask(question))
