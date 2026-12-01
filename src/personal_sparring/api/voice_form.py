"""In-memory `multipart/form-data` reader for voice notes.

Starlette's form parser spools files larger than 1 MB to a temporary file; voice audio must
never touch the disk, so the body is parsed here with python-multipart into memory:

- metadata fields are small and bounded (count and size);
- the `audio` part is buffered only up to `max_audio_bytes`. Beyond that it is counted and
  dropped, so the API can still answer "too long" using the metadata;
- the whole body is capped at `max_body_bytes` (`PayloadTooLarge`).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header

AUDIO_FIELD = "audio"
MAX_FIELDS = 16
MAX_FIELD_BYTES = 1024


class InvalidForm(ValueError):
    """Malformed or unexpected multipart body (never echoes its content)."""


class PayloadTooLarge(ValueError):
    """The request body exceeds the hard cap."""


@dataclass
class VoiceForm:
    fields: dict[str, str]
    audio: bytes
    audio_size: int  # bytes received for the audio part, including any dropped beyond the limit
    over_limit: bool


@dataclass
class _State:
    max_audio_bytes: int
    fields: dict[str, str] = field(default_factory=dict)
    audio: bytearray = field(default_factory=bytearray)
    audio_size: int = 0
    audio_parts: int = 0
    header_name: bytearray = field(default_factory=bytearray)
    header_value: bytearray = field(default_factory=bytearray)
    part_name: str | None = None
    part_data: bytearray = field(default_factory=bytearray)
    complete: bool = False

    @property
    def over_limit(self) -> bool:
        return self.audio_size > self.max_audio_bytes

    # python-multipart callbacks --------------------------------------------------
    def on_part_begin(self) -> None:
        self.part_name = None
        self.part_data = bytearray()

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self.header_name += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self.header_value += data[start:end]

    def on_header_end(self) -> None:
        if bytes(self.header_name).lower() == b"content-disposition":
            _kind, options = parse_options_header(bytes(self.header_value))
            name = options.get(b"name")
            if name is None:
                raise InvalidForm("part without a name")
            self.part_name = name.decode("utf-8", "replace")
            if self.part_name == AUDIO_FIELD:
                self.audio_parts += 1
                if self.audio_parts > 1:
                    raise InvalidForm("more than one audio part")
        self.header_name = bytearray()
        self.header_value = bytearray()

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self.part_name is None:
            raise InvalidForm("part data before its name")
        if self.part_name == AUDIO_FIELD:
            self.audio_size += end - start
            if self.over_limit:
                self.audio = bytearray()  # never keep a partial over-limit note
            else:
                self.audio += data[start:end]
            return
        self.part_data += data[start:end]
        if len(self.part_data) > MAX_FIELD_BYTES:
            raise InvalidForm("field too large")

    def on_part_end(self) -> None:
        if self.part_name is None or self.part_name == AUDIO_FIELD:
            return
        if len(self.fields) >= MAX_FIELDS:
            raise InvalidForm("too many fields")
        self.fields[self.part_name] = self.part_data.decode("utf-8", "replace")

    def on_end(self) -> None:
        self.complete = True


async def read_voice_form(
    content_type: str,
    stream: AsyncIterator[bytes],
    *,
    max_audio_bytes: int,
    max_body_bytes: int,
) -> VoiceForm:
    kind, options = parse_options_header(content_type)
    boundary = options.get(b"boundary")
    if kind != b"multipart/form-data" or not boundary:
        raise InvalidForm("not multipart/form-data")

    state = _State(max_audio_bytes=max_audio_bytes)
    callbacks = {
        "on_part_begin": state.on_part_begin,
        "on_header_field": state.on_header_field,
        "on_header_value": state.on_header_value,
        "on_header_end": state.on_header_end,
        "on_part_data": state.on_part_data,
        "on_part_end": state.on_part_end,
        "on_end": state.on_end,
    }
    parser = MultipartParser(boundary, callbacks)  # type: ignore[arg-type]
    received = 0
    try:
        async for chunk in stream:
            received += len(chunk)
            if received > max_body_bytes:
                raise PayloadTooLarge("body too large")
            parser.write(chunk)
        parser.finalize()
    except MultipartParseError as exc:
        raise InvalidForm("malformed multipart body") from exc

    if not state.complete:
        raise InvalidForm("truncated multipart body")
    if state.audio_parts != 1:
        raise InvalidForm("missing audio part")
    return VoiceForm(
        fields=state.fields,
        audio=bytes(state.audio),
        audio_size=state.audio_size,
        over_limit=state.over_limit,
    )
