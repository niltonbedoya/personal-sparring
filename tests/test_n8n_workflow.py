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


# ------------------------------------------------------------ S3 voice replies
def test_outbound_audio_is_sent_before_the_text():
    workflow = load()
    assert targets(workflow, "Already sent?") == [[], ["Has audio?"]]
    assert targets(workflow, "Has audio?") == [["Audio to file"], ["Has buttons?"]]
    assert targets(workflow, "Audio to file") == [["Send audio"]]
    assert targets(workflow, "Send audio") == [["Has buttons?"]]
    condition = node(workflow, "Has audio?")["parameters"]["conditions"]["boolean"][0]
    assert "audio_base64" in condition["value1"]


def test_dedupe_passes_the_audio_through():
    code = node(load(), "Dedupe")["parameters"]["jsCode"]
    assert "audio_base64: body.audio_base64" in code
    assert "audio_filename" in code


def test_audio_is_converted_from_base64_and_sent_with_send_audio():
    workflow = load()
    convert = node(workflow, "Audio to file")
    assert convert["type"] == "n8n-nodes-base.convertToFile"
    params = convert["parameters"]
    assert (params["operation"], params["sourceProperty"], params["binaryPropertyName"]) == (
        "toBinary",
        "audio_base64",
        "data",
    )
    assert params["options"]["mimeType"] == "audio/mpeg"
    assert "audio_filename" in params["options"]["fileName"]

    send = node(workflow, "Send audio")
    assert send["type"] == "n8n-nodes-base.telegram"
    assert send["parameters"]["operation"] == "sendAudio"
    assert send["parameters"]["binaryData"] is True
    assert send["parameters"]["binaryPropertyName"] == "data"
    assert "$('Dedupe')" in send["parameters"]["chatId"]
    assert send["credentials"] == node(workflow, "Send text")["credentials"]


def test_text_is_still_sent_after_the_audio_with_or_without_buttons():
    workflow = load()
    assert targets(workflow, "Has buttons?") == [["Send with buttons"], ["Send text"]]
    assert targets(workflow, "Send with buttons") == [["Remember sent"]]
    assert targets(workflow, "Send text") == [["Remember sent"]]
    # After "Send audio", $json is Telegram's response: the text path reads Dedupe's output.
    condition = node(workflow, "Has buttons?")["parameters"]["conditions"]["boolean"][0]
    assert "$('Dedupe')" in condition["value1"]
    for name in ("Send text", "Send with buttons"):
        params = node(workflow, name)["parameters"]
        assert "$('Dedupe')" in params["chatId"] and "$('Dedupe')" in params["text"]
    buttons = node(workflow, "Send with buttons")["parameters"]["inlineKeyboard"]["rows"][0]
    assert all("$('Dedupe')" in b["text"] for b in buttons["row"]["buttons"])


def test_audio_delivery_failure_still_sends_the_text():
    # A sendAudio or conversion error (rate limit, rejected file) must not stop the run:
    # the item continues to "Has buttons?", which reads Dedupe's output, so the text arrives.
    workflow = load()
    for name in ("Audio to file", "Send audio"):
        assert node(workflow, name).get("onError") == "continueRegularOutput", name
