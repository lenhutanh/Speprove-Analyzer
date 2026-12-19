import asyncio
from typing import Any

import pytest

from analyzer.audio.audio_decoder import (
    FFMPEG_ARGS,
    FFMPEG_BINARY,
    decode_to_pcm16,
)
from analyzer.audio.audio_type import AudioFormat, detect_audio_format, sniff_audio_format
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from tests.support.runtime_env import capture_analyzer_logs

_WAV_HEADER = b"RIFF\x24\x00\x00\x00WAVEfmt "
_OGG_HEADER = b"OggS\x00\x02\x00\x00"
_WEBM_HEADER = b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81"
_MP4_HEADER = b"\x00\x00\x00\x18ftypisom"
_MP3_ID3_HEADER = b"ID3\x03\x00\x00\x00"
_MP3_SYNC_HEADER = b"\xff\xfb\x90\x00"


class _FakeWriter:
    def __init__(self) -> None:
        self.written = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.written.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FakeReader:
    def __init__(self, chunks: list[bytes], delay: float = 0.0) -> None:
        self._chunks = list(chunks)
        self._delay = delay

    async def read(self, _n: int) -> bytes:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


class _FakeProcess:
    def __init__(
        self,
        *,
        stdout_chunks: list[bytes],
        stderr_chunks: list[bytes] | None = None,
        returncode: int = 0,
        read_delay: float = 0.0,
    ) -> None:
        self.stdin = _FakeWriter()
        self.stdout = _FakeReader(stdout_chunks, delay=read_delay)
        self.stderr = _FakeReader(stderr_chunks or [])
        self._final_returncode = returncode
        self.returncode: int | None = None
        self.killed = False
        self.waited = False

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        self.waited = True
        if self.returncode is None:
            self.returncode = self._final_returncode
        return self.returncode


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (_WAV_HEADER, AudioFormat.WAV),
        (_OGG_HEADER, AudioFormat.OGG),
        (_WEBM_HEADER, AudioFormat.WEBM),
        (_MP4_HEADER, AudioFormat.MP4),
        (_MP3_ID3_HEADER, AudioFormat.MP3),
        (_MP3_SYNC_HEADER, AudioFormat.MP3),
    ],
)
def test_detect_audio_format_recognizes_supported_magic_bytes(
    payload: bytes,
    expected: AudioFormat,
) -> None:
    assert detect_audio_format(payload) == expected
    assert sniff_audio_format(payload) == expected


@pytest.mark.parametrize("payload", [b"", b"not-an-audio-file", b"RIFF\x00\x00\x00\x00AVI "])
def test_sniff_audio_format_rejects_empty_and_unknown_bytes(payload: bytes) -> None:
    with pytest.raises(AppError) as exc_info:
        sniff_audio_format(payload)
    assert exc_info.value.error_code == ERROR_CODES.AUD_001


@pytest.mark.anyio
async def test_decode_to_pcm16_uses_bounded_exec_without_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_call: dict[str, Any] = {}
    pcm_payload = b"\x01\x00" * 1600
    fake_proc = _FakeProcess(stdout_chunks=[pcm_payload], returncode=0)

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured_call["args"] = args
        captured_call["kwargs"] = kwargs
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    decoded = await decode_to_pcm16(
        _WAV_HEADER + b"audio-data",
        max_duration_seconds=10,
        timeout_seconds=5,
    )

    assert captured_call["args"] == (FFMPEG_BINARY, *FFMPEG_ARGS)
    assert captured_call["kwargs"]["env"] == {}
    assert decoded.pcm_bytes == pcm_payload
    assert decoded.audio_format == AudioFormat.WAV
    assert decoded.exit_code == 0


@pytest.mark.anyio
async def test_decode_to_pcm16_kills_process_when_output_cap_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_second_bytes = VAD_LIMITS.sample_rate * VAD_LIMITS.sample_width_bytes
    fake_proc = _FakeProcess(
        stdout_chunks=[b"\x00" * one_second_bytes, b"\x00" * 64],
        returncode=0,
    )

    async def fake_exec(*_args: Any, **_kwargs: Any) -> _FakeProcess:
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    with pytest.raises(AppError) as exc_info:
        await decode_to_pcm16(
            _OGG_HEADER + b"bomb",
            max_duration_seconds=1,
            timeout_seconds=5,
        )

    assert exc_info.value.error_code == ERROR_CODES.AUD_002
    assert fake_proc.killed is True
    assert fake_proc.waited is True


@pytest.mark.anyio
async def test_decode_to_pcm16_kills_hanging_process_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_proc = _FakeProcess(stdout_chunks=[b"\x00" * 100], read_delay=5.0)

    async def fake_exec(*_args: Any, **_kwargs: Any) -> _FakeProcess:
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    with pytest.raises(AppError) as exc_info:
        await decode_to_pcm16(
            _WEBM_HEADER + b"hang",
            max_duration_seconds=10,
            timeout_seconds=1,
        )

    assert exc_info.value.error_code == ERROR_CODES.AUD_001
    assert fake_proc.killed is True
    assert fake_proc.waited is True


@pytest.mark.anyio
async def test_decode_to_pcm16_rejects_nonzero_exit_without_logging_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = capture_analyzer_logs()
    secret_marker = b"AUDIO_SECRET_PAYLOAD_999"
    fake_proc = _FakeProcess(
        stdout_chunks=[],
        stderr_chunks=[b"Invalid data found when processing input"],
        returncode=1,
    )

    async def fake_exec(*_args: Any, **_kwargs: Any) -> _FakeProcess:
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    with pytest.raises(AppError) as exc_info:
        await decode_to_pcm16(
            _MP4_HEADER + secret_marker,
            max_duration_seconds=10,
            timeout_seconds=5,
        )

    assert exc_info.value.error_code == ERROR_CODES.AUD_001
    logs = stream.getvalue()
    assert "Invalid data found" in logs
    assert "AUDIO_SECRET_PAYLOAD_999" not in logs


@pytest.mark.anyio
async def test_decode_to_pcm16_maps_missing_binary_to_service_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_exec(*_args: Any, **_kwargs: Any) -> _FakeProcess:
        raise FileNotFoundError("ffmpeg not found")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    with pytest.raises(AppError) as exc_info:
        await decode_to_pcm16(
            _WAV_HEADER + b"data",
            max_duration_seconds=10,
            timeout_seconds=5,
        )

    assert exc_info.value.error_code == ERROR_CODES.SYS_004
