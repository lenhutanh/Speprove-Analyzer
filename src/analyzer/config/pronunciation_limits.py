from dataclasses import dataclass
from enum import StrEnum


class PronunciationAccent(StrEnum):
    EN_US = "EN_US"
    EN_GB = "EN_GB"


class EditOp(StrEnum):
    MATCH = "MATCH"
    SUBSTITUTION = "SUBSTITUTION"
    DELETION = "DELETION"
    INSERTION = "INSERTION"


ESPEAK_VOICE_BY_ACCENT: dict[PronunciationAccent, str] = {
    PronunciationAccent.EN_US: "en-us",
    PronunciationAccent.EN_GB: "en-gb",
}


@dataclass(frozen=True)
class PronunciationLimits:
    sample_rate: int = 16000
    sample_width_bytes: int = 2
    pcm16_scale: float = 32768.0
    max_reference_text_chars: int = 4000
    max_words: int = 800
    max_chunk_seconds: float = 20.0
    chunk_overlap_seconds: float = 0.25
    min_chunk_seconds: float = 0.2
    ctc_stride_seconds: float = 0.02
    gop_window_max_frames: int = 600
    gop_window_max_phones: int = 60
    gop_window_pad_frames: int = 25
    gop_prune_margin: float = 50.0
    gop_min_occ_norm: float = 1.0
    min_gop: float = -20.0
    log_zero: float = -1e30
    log_gamma_min: float = -80.0
    norm_eps: float = 1e-7
    min_npvi_vowels: int = 2
    max_phone_expansion_frames: int = 12
    inter_word_gap_divisor: int = 4
    inter_word_edge_frames: int = 2
    stderr_log_max_chars: int = 200
    sha256_hex_length: int = 64
    hash_read_chunk_bytes: int = 1024 * 1024
    default_model_name: str = "unknown"
    blank_token: str = "<pad>"
    special_tokens: frozenset[str] = frozenset({"<pad>", "<s>", "</s>", "<unk>"})
    accents: tuple[PronunciationAccent, PronunciationAccent] = (
        PronunciationAccent.EN_US,
        PronunciationAccent.EN_GB,
    )
    ipa_vowel_chars: frozenset[str] = frozenset("aeiouæ\u0251ɒɔəɚɛɜ\u026aɨʊʌʉɵøœɐᵻy\u026f")


PRONUNCIATION_LIMITS = PronunciationLimits()
