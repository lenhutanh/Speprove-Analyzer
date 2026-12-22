import asyncio
import contextlib
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from analyzer.config.pronunciation_limits import (
    ESPEAK_VOICE_BY_ACCENT,
    PRONUNCIATION_LIMITS,
    PronunciationAccent,
)
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.logging.logger import get_logger

_logger = get_logger("analyzer.pronunciation.g2p")

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_BOUNDARY_MARKS_RE = re.compile(r"[ˈˌ‖|_\-\.,;:!?\"()]")
_DROP_MARKS_RE = re.compile(r"[\u0361\u035c\u200d\u200c\ufeff]")

ESPEAK_BINARY = "espeak-ng"

EspeakRunner = Callable[[list[str], str, int], Awaitable[list[str]]]


@dataclass(frozen=True)
class CanonicalPhone:
    symbol: str
    token_id: int
    is_vowel: bool


@dataclass(frozen=True)
class CanonicalWord:
    word_index: int
    word: str
    phones: tuple[CanonicalPhone, ...]

    @property
    def expected_ipa(self) -> str:
        return "".join(phone.symbol for phone in self.phones)


@dataclass(frozen=True)
class CanonicalPronunciation:
    accent: PronunciationAccent
    words: tuple[CanonicalWord, ...]

    @property
    def flat_phones(self) -> tuple[CanonicalPhone, ...]:
        return tuple(phone for word in self.words for phone in word.phones)


def tokenize_reference_words(reference_text: str) -> list[str]:
    words = _WORD_RE.findall(reference_text)
    return words[: PRONUNCIATION_LIMITS.max_words]


def is_vowel_phone(symbol: str) -> bool:
    return any(ch in PRONUNCIATION_LIMITS.ipa_vowel_chars for ch in symbol)


def normalize_ipa_to_vocab(ipa_text: str, vocab: dict[str, int]) -> list[str]:
    no_ties = _DROP_MARKS_RE.sub("", ipa_text)
    cleaned = _BOUNDARY_MARKS_RE.sub(" ", no_ties).strip()
    if not cleaned:
        return []

    special = PRONUNCIATION_LIMITS.special_tokens
    max_token_len = max((len(k) for k in vocab if k not in special), default=1)
    tokens: list[str] = []
    for chunk in cleaned.split():
        idx = 0
        length = len(chunk)
        while idx < length:
            matched: str | None = None
            upper = min(max_token_len, length - idx)
            for size in range(upper, 0, -1):
                candidate = chunk[idx : idx + size]
                if candidate in vocab and candidate not in special:
                    matched = candidate
                    break
            if matched is not None:
                tokens.append(matched)
                idx += len(matched)
            else:
                idx += 1
    return tokens


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    await proc.wait()


async def _exec_espeak(payload_text: str, voice: str, timeout_seconds: int) -> list[str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            ESPEAK_BINARY,
            "-v",
            voice,
            "-q",
            "--ipa",
            "--sep=_",
            "--stdin",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={},
        )
    except OSError as exc:
        _logger.error("espeak-ng failed to start", extra={"reason": type(exc).__name__})
        raise AppError(ERROR_CODES.SYS_004, message="Phonemizer unavailable") from None

    try:
        async with asyncio.timeout(timeout_seconds):
            stdout_bytes, stderr_bytes = await proc.communicate(payload_text.encode("utf-8"))
    except TimeoutError:
        await _terminate_process(proc)
        _logger.warning("espeak-ng timed out", extra={"voice": voice})
        raise AppError(ERROR_CODES.SYS_004, message="Phonemizer timed out") from None
    except BaseException:
        await _terminate_process(proc)
        raise

    if proc.returncode != 0:
        err_text = stderr_bytes.decode("utf-8", errors="replace").strip()[
            : PRONUNCIATION_LIMITS.stderr_log_max_chars
        ]
        _logger.warning(
            "espeak-ng exited with error",
            extra={"voice": voice, "exitCode": proc.returncode, "stderr": err_text},
        )
        raise AppError(ERROR_CODES.SYS_004, message="Phonemizer failed")

    raw_lines = stdout_bytes.decode("utf-8", errors="replace").splitlines()
    return [line.strip() for line in raw_lines if line.strip()]


async def _run_espeak_single_words(
    words: list[str],
    voice: str,
    timeout_seconds: int,
) -> list[str]:
    payload = "\n".join(f"{word}." for word in words) + "\n"
    lines = await _exec_espeak(payload, voice, timeout_seconds)
    if len(lines) == len(words):
        return lines

    _logger.warning(
        "espeak-ng batch line count mismatch; falling back per word",
        extra={"voice": voice, "expectedWords": len(words), "actualLines": len(lines)},
    )
    recovered: list[str] = []
    for word in words:
        word_lines = await _exec_espeak(f"{word}.\n", voice, timeout_seconds)
        recovered.append(" ".join(word_lines))
    return recovered


async def run_espeak_batch(words: list[str], voice: str, timeout_seconds: int) -> list[str]:
    if not words:
        return []

    resolved = [""] * len(words)
    pending: list[tuple[int, int, int]] = [(0, len(words), len(words))]
    singles: list[int] = []

    while pending:
        payload = (
            "\n".join(" ".join(words[start:ctx_end]) + "." for start, _, ctx_end in pending) + "\n"
        )
        lines = await _exec_espeak(payload, voice, timeout_seconds)
        if len(lines) != len(pending):
            for start, keep, _ in pending:
                singles.extend(range(start, start + keep))
            break

        next_pending: list[tuple[int, int, int]] = []
        for (start, keep, ctx_end), line in zip(pending, lines, strict=True):
            tokens = line.split()
            ctx_len = ctx_end - start
            if len(tokens) == ctx_len:
                for offset in range(keep):
                    resolved[start + offset] = tokens[offset]
            elif ctx_len > keep:
                next_pending.append((start, keep, start + keep))
            elif keep == 1:
                resolved[start] = line
            else:
                left_keep = keep // 2
                right_start = start + left_keep
                right_keep = keep - left_keep
                next_pending.append((start, left_keep, right_start + 1))
                next_pending.append((right_start, right_keep, start + keep))
        pending = next_pending

    if singles:
        recovered = await _run_espeak_single_words(
            [words[idx] for idx in singles],
            voice,
            timeout_seconds,
        )
        for idx, ipa in zip(singles, recovered, strict=True):
            resolved[idx] = ipa
    return resolved


class EspeakG2P:
    def __init__(
        self,
        timeout_seconds: int,
        runner: EspeakRunner = run_espeak_batch,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._runner = runner

    async def phonemize(
        self,
        reference_text: str,
        vocab: dict[str, int],
        accents: tuple[PronunciationAccent, ...] = PRONUNCIATION_LIMITS.accents,
    ) -> list[CanonicalPronunciation]:
        words = tokenize_reference_words(reference_text)
        if not words:
            return []

        raw_by_accent = await asyncio.gather(
            *(
                self._runner(words, ESPEAK_VOICE_BY_ACCENT[accent], self._timeout_seconds)
                for accent in accents
            )
        )

        results: list[CanonicalPronunciation] = []
        for accent, ipa_lines in zip(accents, raw_by_accent, strict=True):
            canonical_words: list[CanonicalWord] = []
            for word_index, (word, ipa_line) in enumerate(zip(words, ipa_lines, strict=True)):
                symbols = normalize_ipa_to_vocab(ipa_line, vocab)
                phones = tuple(
                    CanonicalPhone(
                        symbol=sym,
                        token_id=vocab[sym],
                        is_vowel=is_vowel_phone(sym),
                    )
                    for sym in symbols
                )
                canonical_words.append(
                    CanonicalWord(word_index=word_index, word=word, phones=phones)
                )
            results.append(CanonicalPronunciation(accent=accent, words=tuple(canonical_words)))
        return results
