"""The example n8n workflow stays importable and routes text, voice and other messages."""

from __future__ import annotations

import json
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / "docs" / "n8n_telegram_workflow.example.json"


def load() -> dict:
    return json.loads(WORKFLOW.read_text(encoding="utf-8"))


def targets(workflow: dict, source: str) -> list[list[str]]:
    return [[edge["node"] for edge in branch] for branch in workflow["connections"][source]["main"]]


def node(workflow: dict, name: str) -> dict:
    return next(n for n in workflow["nodes"] if n["name"] == name)


def test_every_connection_references_an_existing_node():
    workflow = load()
    names = [n["name"] for n in workflow["nodes"]]
    assert len(names) == len(set(names))
    for source in workflow["connections"]:
        assert source in names
        for branch in targets(workflow, source):
            assert set(branch) <= set(names)


def test_credentials_are_placeholders_only():
    for n in load()["nodes"]:
        for credential in n.get("credentials", {}).values():
            assert credential["id"] == "REPLACE_ME"


def test_non_text_messages_go_to_voice_or_unsupported():
    workflow = load()
    assert targets(workflow, "Has text?") == [["Forward message to API"], ["Has voice?"]]
    assert targets(workflow, "Has voice?") == [["Download voice"], ["Forward unsupported to API"]]
    assert targets(workflow, "Download voice") == [["Forward voice to API"]]


def test_voice_is_downloaded_by_n8n_and_posted_as_multipart():
    workflow = load()
    download = node(workflow, "Download voice")
    assert download["parameters"]["resource"] == "file"
    assert download["parameters"]["download"] is True
    assert "message.voice.file_id" in download["parameters"]["fileId"]
    assert download["credentials"] == node(workflow, "Answer button press")["credentials"]

    forward = node(workflow, "Forward voice to API")["parameters"]
    assert forward["url"] == "http://personal-sparring-api:8000/webhook/voice"
    assert forward["contentType"] == "multipart-form-data"
    fields = {p["name"]: p for p in forward["bodyParameters"]["parameters"]}
    assert fields["audio"]["parameterType"] == "formBinaryData"
    assert {"update_id", "chat_id", "duration", "mime_type"} <= set(fields)
    assert (
        node(workflow, "Forward voice to API")["credentials"]
        == node(workflow, "Forward message to API")["credentials"]
    )


def test_unsupported_messages_are_forwarded_to_the_api():
    forward = node(load(), "Forward unsupported to API")["parameters"]
    assert forward["url"] == "http://personal-sparring-api:8000/webhook/unsupported"
    assert "update_id" in forward["jsonBody"] and "chat.id" in forward["jsonBody"]
