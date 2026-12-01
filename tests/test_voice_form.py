"""In-memory multipart reader for voice notes: bounded memory, no temporary files."""

from __future__ import annotations

import asyncio
import tempfile

import pytest

from personal_sparring.api.voice_form import (
    InvalidForm,
    PayloadTooLarge,
    read_voice_form,
)

BOUNDARY = "testboundary123"
CONTENT_TYPE = f"multipart/form-data; boundary={BOUNDARY}"


def multipart(fields: dict[str, str], audio: bytes | None, *, audio_name: str = "audio") -> bytes:
    body = b""
    for name, value in fields.items():
        body += (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
            + value.encode()
            + b"\r\n"
        )
    if audio is not None:
        body += (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{audio_name}"; '
            f'filename="voice.ogg"\r\nContent-Type: audio/ogg\r\n\r\n'.encode()
            + audio
            + b"\r\n"
        )
    return body + f"--{BOUNDARY}--\r\n".encode()


async def chunks(data: bytes, size: int = 7):
    for start in range(0, len(data), size):
        yield data[start : start + size]


def read(data: bytes, *, content_type=CONTENT_TYPE, max_audio=1000, max_body=100_000):
    return asyncio.run(
        read_voice_form(
            content_type, chunks(data), max_audio_bytes=max_audio, max_body_bytes=max_body
        )
    )


def test_reads_fields_and_audio_from_chunked_stream():
    form = read(multipart({"update_id": "5", "from_name": "Añil"}, b"\x00\xffOGG"))
    assert form.fields == {"update_id": "5", "from_name": "Añil"}
    assert form.audio == b"\x00\xffOGG"
    assert form.audio_size == 5
    assert form.over_limit is False


def test_audio_beyond_the_limit_is_counted_but_not_buffered():
    form = read(multipart({"update_id": "5"}, b"a" * 50), max_audio=10)
    assert form.audio_size == 50
    assert form.over_limit is True
    assert form.audio == b""  # nothing kept once the limit is crossed
    assert form.fields == {"update_id": "5"}  # metadata still available for the reply


def test_body_beyond_the_hard_cap_is_rejected():
    with pytest.raises(PayloadTooLarge):
        read(multipart({}, b"a" * 500), max_body=200)


def test_never_creates_temporary_files(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("audio must stay in memory")

    for name in ("SpooledTemporaryFile", "TemporaryFile", "NamedTemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, forbidden)
    form = read(multipart({"update_id": "1"}, b"z" * 5000), max_audio=10_000)
    assert form.audio_size == 5000


@pytest.mark.parametrize(
    ("data", "content_type"),
    [
        (multipart({"update_id": "1"}, None), CONTENT_TYPE),  # no audio part
        (multipart({"update_id": "1"}, b"a"), "application/json"),
        (multipart({"update_id": "1"}, b"a"), "multipart/form-data"),  # no boundary
        (multipart({"note": "x" * 2000}, b"a"), CONTENT_TYPE),  # oversized field
        (multipart({f"f{i}": "1" for i in range(40)}, b"a"), CONTENT_TYPE),  # too many fields
        (multipart({"update_id": "1"}, b"abc")[:-12], CONTENT_TYPE),  # truncated body
    ],
)
def test_malformed_forms_are_invalid(data, content_type):
    with pytest.raises(InvalidForm):
        read(data, content_type=content_type)


def test_two_audio_parts_are_invalid():
    body = multipart({}, b"a")[: -len(f"--{BOUNDARY}--\r\n")]
    body += multipart({}, b"b")
    with pytest.raises(InvalidForm):
        read(body)
