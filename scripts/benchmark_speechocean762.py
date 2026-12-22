from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from analyzer.config.pronunciation_limits import PronunciationAccent
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.pronunciation.ctc_gop import PronunciationAnalysis, score_pronunciation
from analyzer.pronunciation.g2p import (
    CanonicalPhone,
    CanonicalPronunciation,
    CanonicalWord,
    EspeakG2P,
    is_vowel_phone,
)
from analyzer.pronunciation.model import PronunciationModel
from analyzer.vad.model import VadFrameAnalysis

ARPABET_TO_IPA: dict[str, str] = {
    "AA": "ɑː",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔː",
    "AW": "aʊ",
    "AX": "ə",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ɜː",
    "EY": "eɪ",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "iː",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "uː",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}
UNSTRESSED_ARPABET_TO_IPA: dict[str, str] = {"AH0": "ə", "ER0": "ɚ"}

ANY_DEVIATION_BELOW = 2.0
CLEAR_ERROR_MAX = 0.5
CORRECT_WORD_MIN = 9.0
AUDIT_MIN_COUNT = 5
AUDIT_TOP_N = 20


def strip_arpabet_stress(phone: str) -> str:
    return "".join(ch for ch in phone.upper() if not ch.isdigit())


def arpabet_to_ipa(phone: str) -> str:
    unstressed = UNSTRESSED_ARPABET_TO_IPA.get(phone.upper())
    return unstressed or ARPABET_TO_IPA.get(strip_arpabet_stress(phone), "")


def dataset_pronunciation(
    words: Sequence[dict[str, object]], vocab: dict[str, int]
) -> CanonicalPronunciation:
    canonical_words: list[CanonicalWord] = []
    for word_index, word in enumerate(words):
        symbols = [arpabet_to_ipa(str(phone)) for phone in word["phones"]]  # type: ignore[attr-defined]
        canonical_words.append(
            CanonicalWord(
                word_index=word_index,
                word=str(word["text"]).lower(),
                phones=tuple(
                    CanonicalPhone(symbol=sym, token_id=vocab[sym], is_vowel=is_vowel_phone(sym))
                    for sym in symbols
                ),
            )
        )
    return CanonicalPronunciation(accent=PronunciationAccent.EN_US, words=tuple(canonical_words))


def pearson_corr(x: list[float], y: list[float]) -> float:
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if math.isclose(float(np.std(ax)), 0.0, abs_tol=1e-12) or math.isclose(
        float(np.std(ay)), 0.0, abs_tol=1e-12
    ):
        return 0.0
    return float(np.corrcoef(ax, ay)[0, 1])


def _ranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    last_rank = np.cumsum(counts)
    average_rank = last_rank - (counts - 1) / 2.0
    return average_rank[inverse].astype(np.float64)


def spearman_corr(x: list[float], y: list[float]) -> float:
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    return pearson_corr(_ranks(np.asarray(x, dtype=np.float64)).tolist(), _ranks(np.asarray(y, dtype=np.float64)).tolist())


def binary_roc_auc(y_true_bad: list[int], scores_lower_is_worse: list[float]) -> float:
    n = len(y_true_bad)
    if n == 0 or n != len(scores_lower_is_worse):
        return 0.0
    labels = np.asarray(y_true_bad, dtype=np.int32)
    n_pos = int(np.sum(labels == 1))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    risk = -np.asarray(scores_lower_is_worse, dtype=np.float64)
    order = np.argsort(risk, kind="mergesort")
    sorted_risk = risk[order]
    sorted_labels = labels[order]

    ranks = np.empty(n, dtype=np.float64)
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and math.isclose(
            float(sorted_risk[end]), float(sorted_risk[idx]), rel_tol=0.0, abs_tol=1e-12
        ):
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        ranks[idx:end] = avg_rank
        idx = end

    rank_sum_pos = float(np.sum(ranks[sorted_labels == 1]))
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def fit_logistic_calibration(gops: list[float], human_0_10: list[float]) -> dict[str, float]:
    best = {"midpoint": -2.5, "slope": 1.2, "mae": 1e9}
    gx = np.asarray(gops, dtype=np.float64)
    hy = np.asarray(human_0_10, dtype=np.float64) * 10.0
    for midpoint in np.linspace(-10.0, -0.2, 99):
        for slope in np.linspace(0.2, 3.0, 29):
            pred = 100.0 / (1.0 + np.exp(-slope * (gx - midpoint)))
            mae = float(np.mean(np.abs(pred - hy)))
            if mae < best["mae"]:
                best = {"midpoint": round(float(midpoint), 3), "slope": round(float(slope), 3), "mae": round(mae, 3)}
    return best


def _full_speech_vad(pcm_bytes: bytes) -> VadFrameAnalysis:
    total_samples = len(pcm_bytes) // VAD_LIMITS.sample_width_bytes
    num_windows = max(1, (total_samples + VAD_LIMITS.window_samples - 1) // VAD_LIMITS.window_samples)
    total_seconds = round(total_samples / VAD_LIMITS.sample_rate, 3)
    return VadFrameAnalysis(
        speech_mask=np.ones(num_windows, dtype=np.bool_),
        total_samples=total_samples,
        speech_seconds=total_seconds,
        total_seconds=total_seconds,
    )


@dataclass
class LevelScores:
    utt_pred: list[float] = field(default_factory=list)
    utt_gold: list[float] = field(default_factory=list)
    word_pred: list[float] = field(default_factory=list)
    word_min_pred: list[float] = field(default_factory=list)
    word_gold: list[float] = field(default_factory=list)
    phone_pred: list[float] = field(default_factory=list)
    phone_gold: list[float] = field(default_factory=list)
    dataset_phone_count: int = 0
    correct_word_gops: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    correct_phone_gops: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def add(self, analysis: PronunciationAnalysis, sample: dict[str, object]) -> None:
        gold_words: list[dict[str, object]] = sample["words"]  # type: ignore[assignment]
        self.dataset_phone_count += sum(len(w["phones"]) for w in gold_words)  # type: ignore[arg-type]
        self.utt_pred.append(analysis.gop_mean)
        self.utt_gold.append(float(sample["accuracy"]))  # type: ignore[arg-type]
        if len(analysis.words) != len(gold_words):
            return
        for pred_word, gold_word in zip(analysis.words, gold_words, strict=True):
            word_accuracy = float(gold_word["accuracy"])  # type: ignore[arg-type]
            is_correct = word_accuracy >= CORRECT_WORD_MIN
            self.word_pred.append(pred_word.gop_mean)
            self.word_min_pred.append(
                min((p.gop for p in pred_word.phonemes), default=pred_word.gop_mean)
            )
            self.word_gold.append(word_accuracy)
            if is_correct:
                self.correct_word_gops[str(gold_word["text"]).lower()].append(pred_word.gop_mean)
                for phone in pred_word.phonemes:
                    self.correct_phone_gops[phone.symbol].append(phone.gop)
            gold_accuracies: list[float] = gold_word["phones-accuracy"]  # type: ignore[assignment]
            if len(pred_word.phonemes) == len(gold_accuracies):
                self.phone_pred.extend(p.gop for p in pred_word.phonemes)
                self.phone_gold.extend(float(acc) for acc in gold_accuracies)

    def metrics(self) -> dict[str, object]:
        any_deviation = [1 if acc < ANY_DEVIATION_BELOW else 0 for acc in self.phone_gold]
        clear_error = [1 if acc <= CLEAR_ERROR_MAX else 0 for acc in self.phone_gold]
        return {
            "count": len(self.utt_pred),
            "wordCount": len(self.word_pred),
            "phoneCount": len(self.phone_pred),
            "phoneCoverage": round(len(self.phone_pred) / max(1, self.dataset_phone_count), 4),
            "utterancePcc": round(pearson_corr(self.utt_pred, self.utt_gold), 4),
            "utteranceSrcc": round(spearman_corr(self.utt_pred, self.utt_gold), 4),
            "wordPcc": round(pearson_corr(self.word_pred, self.word_gold), 4),
            "wordMinPcc": round(pearson_corr(self.word_min_pred, self.word_gold), 4),
            "phonePcc": round(pearson_corr(self.phone_pred, self.phone_gold), 4),
            "phoneMispronunciationAuc": round(binary_roc_auc(any_deviation, self.phone_pred), 4),
            "phoneClearErrorAuc": round(binary_roc_auc(clear_error, self.phone_pred), 4),
        }

    def audit(self) -> dict[str, object]:
        return {
            "lowestGopCorrectWords": lowest_mean_gop(self.correct_word_gops),
            "lowestGopCorrectPhones": lowest_mean_gop(self.correct_phone_gops),
        }


@dataclass
class SplitResult:
    end_to_end: LevelScores = field(default_factory=LevelScores)
    dataset_phones: LevelScores = field(default_factory=LevelScores)
    latencies_ms: list[float] = field(default_factory=list)


def lowest_mean_gop(gops_by_key: dict[str, list[float]]) -> list[dict[str, object]]:
    frequent = [
        {"key": key, "count": len(gops), "meanGop": round(float(np.mean(gops)), 3)}
        for key, gops in gops_by_key.items()
        if len(gops) >= AUDIT_MIN_COUNT
    ]
    return sorted(frequent, key=lambda item: item["meanGop"])[:AUDIT_TOP_N]  # type: ignore[arg-type,return-value]


async def evaluate_split(
    split_name: str,
    dataset_split: object,
    model: PronunciationModel,
    g2p: EspeakG2P,
    max_samples: int | None,
    normalize_by_occ: bool = True,
) -> SplitResult:
    result = SplitResult()
    total_target = max_samples if max_samples is not None else len(dataset_split)  # type: ignore[arg-type]

    for idx, sample in enumerate(dataset_split):  # type: ignore[arg-type]
        if max_samples is not None and idx >= max_samples:
            break
        waveform = np.asarray(sample["audio"]["array"], dtype=np.float32)
        pcm_bytes = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
        text = str(sample["text"]).lower()
        vad = _full_speech_vad(pcm_bytes)

        def score(
            log_probs: np.ndarray,
            candidates: list[CanonicalPronunciation],
            vad: VadFrameAnalysis = vad,
        ) -> PronunciationAnalysis:
            return score_pronunciation(
                log_probs=log_probs,
                candidates=candidates,
                id_to_token=model.id_to_token,
                audio_duration=vad.total_seconds,
                speech_duration=vad.speech_seconds,
                blank_id=model.blank_id,
                special_token_ids=model.special_token_ids,
                model_name=model.model_name,
                normalize_by_occ=normalize_by_occ,
            )

        t0 = time.perf_counter()
        candidates = await g2p.phonemize(text, model.vocab)
        log_probs = model.infer_pcm16(pcm_bytes, vad)
        end_to_end = score(log_probs, candidates)
        result.latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        result.end_to_end.add(end_to_end, sample)
        result.dataset_phones.add(
            score(log_probs, [dataset_pronunciation(sample["words"], model.vocab)]), sample
        )
        done = idx + 1
        if done % 25 == 0 or done == total_target:
            print(
                f"[{split_name}] {done}/{total_target} (mean={np.mean(result.latencies_ms):.0f}ms)",
                file=sys.stderr,
                flush=True,
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark analyzer CTC-GOP on mispeech/speechocean762.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vocab-path", default="models/wav2vec2_vocab.json")
    parser.add_argument("--sha256-path", default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--no-occ-norm", action="store_true")
    args = parser.parse_args()

    from datasets import Audio, load_dataset

    dataset = load_dataset("mispeech/speechocean762").cast_column("audio", Audio(sampling_rate=16000))
    model = PronunciationModel(
        model_path=args.model_path,
        vocab_path=args.vocab_path,
        sha256_path=args.sha256_path,
        intra_op_threads=args.threads,
    )
    model.load()
    g2p = EspeakG2P(timeout_seconds=10)
    normalize_by_occ = not args.no_occ_norm

    report: dict[str, object] = {"normalizeByOcc": normalize_by_occ}
    if args.calibrate:
        train_res = asyncio.run(
            evaluate_split("train", dataset["train"], model, g2p, args.max_samples, normalize_by_occ)
        )
        report["calibrationFromTrain"] = fit_logistic_calibration(
            train_res.end_to_end.utt_pred, train_res.end_to_end.utt_gold
        )
        report["auditFromTrain"] = train_res.end_to_end.audit()

    test_res = asyncio.run(
        evaluate_split("test", dataset["test"], model, g2p, args.max_samples, normalize_by_occ)
    )
    report["test"] = {
        "endToEnd": test_res.end_to_end.metrics(),
        "datasetPhones": test_res.dataset_phones.metrics(),
        "meanLatencyMs": round(float(np.mean(test_res.latencies_ms)), 1),
        "p95LatencyMs": round(float(np.percentile(test_res.latencies_ms, 95)), 1),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
