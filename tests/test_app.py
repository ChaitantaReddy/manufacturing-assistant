from fastapi.testclient import TestClient
from agent import ask
from api import app

def test_retrieval_and_filter():
    client = TestClient(app)
    assert client.get("/search", params={"q": "harness bend radius"}).json()[0]["source"] == "wiring.md"
    assert len(client.get("/nonconformances", params={"station": "wiring", "status": "open"}).json()) == 2

def test_agent_runs_requested_tool():
    replies = iter([
        {"role": "assistant", "content": "", "tool_calls": [{"function": {
            "name": "list_nonconformances", "arguments": {"status": "open"}}}]},
        {"role": "assistant", "content": "3 open records."}])
    result = ask("What is open?", chat=lambda messages: next(replies))
    assert result["tools_used"] == ["list_nonconformances"]
