from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.pronunciation.ctc_gop import score_pronunciation
from analyzer.pronunciation.g2p import EspeakG2P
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


def strip_arpabet_stress(phone: str) -> str:
    return "".join(ch for ch in phone.upper() if not ch.isdigit())


def arpabet_to_ipa(phone: str) -> str:
    return ARPABET_TO_IPA.get(strip_arpabet_stress(phone), "")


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
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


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


async def evaluate_split(
    split_name: str,
    dataset_split: object,
    model: PronunciationModel,
    g2p: EspeakG2P,
    max_samples: int | None,
    normalize_by_occ: bool = True,
) -> dict[str, object]:
    utt_pred: list[float] = []
    utt_gold: list[float] = []
    word_pred: list[float] = []
    word_min_pred: list[float] = []
    word_gold: list[float] = []
    phone_pred: list[float] = []
    phone_gold: list[float] = []
    phone_is_bad: list[int] = []
    latencies_ms: list[float] = []
    total_target = max_samples if max_samples is not None else len(dataset_split)  # type: ignore[arg-type]

    for idx, sample in enumerate(dataset_split):  # type: ignore[arg-type]
        if max_samples is not None and idx >= max_samples:
            break
        audio = sample["audio"]
        waveform = np.asarray(audio["array"], dtype=np.float32)
        pcm_bytes = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
        text = str(sample["text"])
        vad = _full_speech_vad(pcm_bytes)

        t0 = time.perf_counter()
        candidates = await g2p.phonemize(text, model.vocab)
        log_probs = model.infer_pcm16(pcm_bytes, vad)
        analysis = score_pronunciation(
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
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        done = idx + 1
        if done % 25 == 0 or done == total_target:
            print(
                f"[{split_name}] {done}/{total_target} (mean={np.mean(latencies_ms):.0f}ms)",
                file=sys.stderr,
                flush=True,
            )

        utt_pred.append(analysis.gop_mean)
        utt_gold.append(float(sample["accuracy"]))

        gold_words = sample.get("words", [])
        if len(analysis.words) == len(gold_words):
            for pred_w, gold_w in zip(analysis.words, gold_words, strict=True):
                word_pred.append(pred_w.gop_mean)
                word_min_pred.append(
                    min((p.gop for p in pred_w.phonemes), default=pred_w.gop_mean)
                )
                word_gold.append(float(gold_w["accuracy"]))
                gold_phones = gold_w.get("phones", [])
                gold_accs = gold_w.get("phones-accuracy", [])
                if len(pred_w.phonemes) == len(gold_phones) == len(gold_accs):
                    for pred_p, gold_acc in zip(pred_w.phonemes, gold_accs, strict=True):
                        acc_val = float(gold_acc)
                        phone_pred.append(pred_p.gop)
                        phone_gold.append(acc_val)
                        phone_is_bad.append(1 if acc_val < 2.0 else 0)

    return {
        "count": len(utt_pred),
        "wordCount": len(word_pred),
        "phoneCount": len(phone_pred),
        "utterancePcc": round(pearson_corr(utt_pred, utt_gold), 4),
        "utteranceSrcc": round(spearman_corr(utt_pred, utt_gold), 4),
        "wordPcc": round(pearson_corr(word_pred, word_gold), 4),
        "wordMinPcc": round(pearson_corr(word_min_pred, word_gold), 4),
        "phonePcc": round(pearson_corr(phone_pred, phone_gold), 4),
        "phoneMispronunciationAuc": round(binary_roc_auc(phone_is_bad, phone_pred), 4),
        "meanLatencyMs": round(float(np.mean(latencies_ms)), 1) if latencies_ms else 0.0,
        "p95LatencyMs": round(float(np.percentile(latencies_ms, 95)), 1) if latencies_ms else 0.0,
        "rawUttPred": utt_pred,
        "rawUttGold": utt_gold,
    }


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
            train_res["rawUttPred"],  # type: ignore[arg-type]
            train_res["rawUttGold"],  # type: ignore[arg-type]
        )

    test_res = asyncio.run(
        evaluate_split("test", dataset["test"], model, g2p, args.max_samples, normalize_by_occ)
    )
    test_res.pop("rawUttPred", None)
    test_res.pop("rawUttGold", None)
    report["test"] = test_res
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
