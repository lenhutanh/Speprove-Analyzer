from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi import Request
from python_multipart.multipart import MultipartParser, parse_options_header

if TYPE_CHECKING:
    from python_multipart.multipart import MultipartCallbacks

from analyzer.audio.stream_reader import read_limited_body
from analyzer.config.pronunciation_limits import PRONUNCIATION_LIMITS
from analyzer.core.errors.error_codes import ERROR_CODES, AppError

_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


@dataclass(frozen=True)
class PronunciationUpload:
    audio_bytes: bytes
    reference_text: str


def parse_pronunciation_multipart(content_type: str, body: bytes) -> PronunciationUpload:
    media_type_bytes, params = parse_options_header(content_type.encode("latin-1", errors="ignore"))
    if media_type_bytes.lower() != b"multipart/form-data":
        raise AppError(ERROR_CODES.REQ_001, message="Content-Type must be multipart/form-data")

    boundary = params.get(b"boundary")
    if not boundary:
        raise AppError(ERROR_CODES.REQ_001, message="Missing multipart boundary")

    parts: dict[str, bytearray] = {}
    current_name: str | None = None
    header_name = bytearray()
    header_value = bytearray()

    def on_part_begin() -> None:
        nonlocal current_name
        current_name = None
        header_name.clear()
        header_value.clear()

    def on_header_field(data: bytes, start: int, end: int) -> None:
        header_name.extend(data[start:end])

    def on_header_value(data: bytes, start: int, end: int) -> None:
        header_value.extend(data[start:end])

    def on_header_end() -> None:
        nonlocal current_name
        name_lower = bytes(header_name).decode("latin-1", errors="ignore").strip().lower()
        if name_lower == "content-disposition":
            _, disp_params = parse_options_header(bytes(header_value))
            raw_field = disp_params.get(b"name")
            if raw_field:
                current_name = raw_field.decode("utf-8", errors="ignore")
                parts.setdefault(current_name, bytearray())
        header_name.clear()
        header_value.clear()

    def on_part_data(data: bytes, start: int, end: int) -> None:
        if current_name is not None and current_name in parts:
            parts[current_name].extend(data[start:end])

    callbacks: MultipartCallbacks = {
        "on_part_begin": on_part_begin,
        "on_header_field": on_header_field,
        "on_header_value": on_header_value,
        "on_header_end": on_header_end,
        "on_part_data": on_part_data,
    }

    try:
        parser = MultipartParser(boundary, callbacks)
        parser.write(body)
        parser.finalize()
    except Exception as exc:
        raise AppError(ERROR_CODES.REQ_001, message="Malformed multipart payload") from exc

    raw_audio = parts.get("audio")
    if not raw_audio:
        raise AppError(ERROR_CODES.REQ_001, message="Missing audio part")

    raw_text = parts.get("referenceText")
    if raw_text is None:
        raise AppError(ERROR_CODES.REQ_001, message="Missing referenceText part")

    try:
        reference_text = bytes(raw_text).decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise AppError(ERROR_CODES.REQ_001, message="referenceText must be valid UTF-8") from exc

    if (
        not reference_text
        or len(reference_text) > PRONUNCIATION_LIMITS.max_reference_text_chars
        or _HAS_ALNUM_RE.search(reference_text) is None
    ):
        raise AppError(ERROR_CODES.REQ_001, message="Invalid referenceText")

    return PronunciationUpload(audio_bytes=bytes(raw_audio), reference_text=reference_text)


async def read_pronunciation_upload(request: Request) -> PronunciationUpload:
    body = await read_limited_body(request)
    content_type = request.headers.get("content-type", "")
    return parse_pronunciation_multipart(content_type, body)
