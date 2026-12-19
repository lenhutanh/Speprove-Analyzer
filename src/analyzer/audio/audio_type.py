from enum import StrEnum

from analyzer.core.errors.error_codes import ERROR_CODES, AppError


class AudioFormat(StrEnum):
    WAV = "wav"
    OGG = "ogg"
    MP3 = "mp3"
    MP4 = "mp4"
    WEBM = "webm"


def _is_mpeg_frame_sync(data: bytes) -> bool:
    if len(data) < 2:
        return False
    b0, b1 = data[0], data[1]
    return b0 == 0xFF and (b1 & 0xE0) == 0xE0 and (b1 & 0x18) != 0x08 and (b1 & 0x06) != 0x00


def detect_audio_format(data: bytes) -> AudioFormat | None:
    if not data:
        return None
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return AudioFormat.WAV
    if len(data) >= 4 and data[:4] == b"OggS":
        return AudioFormat.OGG
    if len(data) >= 4 and data[:4] == b"\x1a\x45\xdf\xa3":
        return AudioFormat.WEBM
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return AudioFormat.MP4
    if data[:3] == b"ID3" or _is_mpeg_frame_sync(data):
        return AudioFormat.MP3
    return None


def sniff_audio_format(data: bytes) -> AudioFormat:
    detected = detect_audio_format(data)
    if detected is None:
        raise AppError(ERROR_CODES.AUD_001)
    return detected
