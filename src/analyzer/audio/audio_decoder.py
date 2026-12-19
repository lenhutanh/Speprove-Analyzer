import asyncio
import contextlib
from dataclasses import dataclass

from analyzer.audio.audio_type import AudioFormat, sniff_audio_format
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.logging.logger import get_logger

_logger = get_logger("analyzer.audio_decoder")

_READ_CHUNK_BYTES = 65536
_STDERR_READ_LIMIT = VAD_LIMITS.stderr_log_max_chars * 4

FFMPEG_BINARY = "ffmpeg"
FFMPEG_ARGS: tuple[str, ...] = (
    "-nostdin",
    "-hide_banner",
    "-loglevel",
    "error",
    "-protocol_whitelist",
    "pipe",
    "-i",
    "pipe:0",
    "-vn",
    "-sn",
    "-dn",
    "-ac",
    "1",
    "-ar",
    str(VAD_LIMITS.sample_rate),
    "-f",
    "s16le",
    "pipe:1",
)


@dataclass(frozen=True)
class DecodedAudio:
    pcm_bytes: bytes
    audio_format: AudioFormat
    exit_code: int


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.kill()
    except ProcessLookupError:
        return
    await proc.wait()


async def _write_stdin(writer: asyncio.StreamWriter | None, payload: bytes) -> None:
    if writer is None:
        return
    try:
        writer.write(payload)
        await writer.drain()
    except BrokenPipeError, ConnectionResetError:
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


async def _read_bounded_stdout(
    reader: asyncio.StreamReader | None,
    max_bytes: int,
    proc: asyncio.subprocess.Process,
) -> tuple[bytes, bool]:
    if reader is None:
        return b"", False
    chunks = bytearray()
    while True:
        chunk = await reader.read(_READ_CHUNK_BYTES)
        if not chunk:
            return bytes(chunks), False
        chunks.extend(chunk)
        if len(chunks) > max_bytes:
            await _terminate_process(proc)
            return b"", True


async def _read_truncated_stderr(reader: asyncio.StreamReader | None) -> str:
    if reader is None:
        return ""
    captured = bytearray()
    while True:
        chunk = await reader.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        remaining = _STDERR_READ_LIMIT - len(captured)
        if remaining > 0:
            captured.extend(chunk[:remaining])
    text = captured.decode("utf-8", errors="replace").strip()
    return text[: VAD_LIMITS.stderr_log_max_chars]


async def decode_to_pcm16(
    audio_bytes: bytes,
    *,
    max_duration_seconds: int,
    timeout_seconds: int,
) -> DecodedAudio:
    audio_format = sniff_audio_format(audio_bytes)
    max_pcm_bytes = max_duration_seconds * VAD_LIMITS.sample_rate * VAD_LIMITS.sample_width_bytes

    try:
        proc = await asyncio.create_subprocess_exec(
            FFMPEG_BINARY,
            *FFMPEG_ARGS,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={},
        )
    except OSError as exc:
        _logger.error("decoder process failed to start", extra={"reason": type(exc).__name__})
        raise AppError(ERROR_CODES.SYS_004, message="Audio decoder unavailable") from None

    exceeded_cap = False
    pcm_bytes = b""
    stderr_text = ""

    try:
        async with asyncio.timeout(timeout_seconds):
            _, (pcm_bytes, exceeded_cap), stderr_text = await asyncio.gather(
                _write_stdin(proc.stdin, audio_bytes),
                _read_bounded_stdout(proc.stdout, max_pcm_bytes, proc),
                _read_truncated_stderr(proc.stderr),
            )
            exit_code = await proc.wait()
    except TimeoutError:
        await _terminate_process(proc)
        _logger.warning("decoder timed out", extra={"timeoutSeconds": timeout_seconds})
        raise AppError(ERROR_CODES.AUD_001) from None
    except BaseException:
        await _terminate_process(proc)
        raise

    if exceeded_cap:
        _logger.warning(
            "decoded audio exceeded duration cap",
            extra={"maxDurationSeconds": max_duration_seconds, "format": audio_format.value},
        )
        raise AppError(ERROR_CODES.AUD_002)

    if exit_code != 0 or not pcm_bytes:
        _logger.warning(
            "decoder rejected audio",
            extra={
                "exitCode": exit_code,
                "format": audio_format.value,
                "stderr": stderr_text,
            },
        )
        raise AppError(ERROR_CODES.AUD_001)

    remainder = len(pcm_bytes) % VAD_LIMITS.sample_width_bytes
    if remainder:
        pcm_bytes = pcm_bytes[:-remainder]
    if not pcm_bytes:
        raise AppError(ERROR_CODES.AUD_001)

    return DecodedAudio(pcm_bytes=pcm_bytes, audio_format=audio_format, exit_code=exit_code)
