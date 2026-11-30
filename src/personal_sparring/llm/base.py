"""Provider-agnostic LLM port, test double and structured-output helper."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMCall:
    purpose: str
    messages: list[Message]


class LLMError(RuntimeError):
    """The LLM call failed or returned unusable output. Messages never carry secrets."""


class LLMUnavailableError(LLMError):
    """No LLM provider is configured (offline mode)."""


class LLMClient(Protocol):
    def complete(self, messages: Sequence[Message], *, purpose: str) -> str: ...


Responder = list[str] | Callable[[list[Message]], str]


@dataclass
class FakeLLM:
    """Deterministic LLM for tests: scripted responses keyed by `purpose`."""

    script: dict[str, Responder] = field(default_factory=dict)
    calls: list[LLMCall] = field(default_factory=list)

    def complete(self, messages: Sequence[Message], *, purpose: str) -> str:
        msgs = list(messages)
        self.calls.append(LLMCall(purpose=purpose, messages=msgs))
        responder = self.script.get(purpose)
        assert responder is not None, f"FakeLLM has no script for purpose={purpose!r}"
        if callable(responder):
            return responder(msgs)
        assert responder, f"FakeLLM script exhausted for purpose={purpose!r}"
        return responder.pop(0)

    def purposes(self) -> list[str]:
        return [call.purpose for call in self.calls]


class OfflineLLM:
    """Used when LLM_PROVIDER=fake: every call reports that no model is configured."""

    def complete(self, messages: Sequence[Message], *, purpose: str) -> str:
        raise LLMUnavailableError("no LLM provider configured")


_FENCE = re.compile(r"```(?:json)?\s*(?P<body>.*?)```", re.S)


def extract_json(text: str) -> str:
    fenced = _FENCE.search(text)
    candidate = fenced.group("body") if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    return candidate[start : end + 1]


def _schema_instruction(schema: type[BaseModel]) -> str:
    return (
        "Respond ONLY with a JSON object (no prose, no code fences) that matches this "
        f"JSON schema:\n{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )


def complete_structured[T: BaseModel](
    llm: LLMClient,
    messages: Sequence[Message],
    schema: type[T],
    *,
    purpose: str,
    attempts: int = 2,
) -> T:
    """Ask for JSON matching `schema`; on invalid output, ask once more to repair it."""
    conversation = [*messages, Message("user", _schema_instruction(schema))]
    for attempt in range(attempts):
        raw = llm.complete(conversation, purpose=purpose)
        try:
            return schema.model_validate_json(extract_json(raw))
        except (ValueError, ValidationError):
            if attempt == attempts - 1:
                break
            conversation = [
                *conversation,
                Message("assistant", raw),
                Message(
                    "user",
                    "Your previous answer was not valid JSON for the schema. "
                    + _schema_instruction(schema),
                ),
            ]
    raise LLMError(f"invalid structured output for purpose={purpose}")
