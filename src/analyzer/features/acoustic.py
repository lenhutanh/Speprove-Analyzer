import math
from dataclasses import dataclass

import numpy as np
import parselmouth
from numpy.typing import NDArray

from analyzer.config.speech_features_limits import SPEECH_FEATURES_LIMITS
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.vad.model import VadFrameAnalysis

_PCM16_SCALE = 32768.0


@dataclass(frozen=True)
class AcousticMetrics:
    speech_seconds: float
    total_seconds: float
    speech_ratio: float
    snr_db: float | None
    clipping_ratio: float
    voiced_ratio: float
    f0_mean_hz: float | None
    f0_sd_semitones: float | None
    f0_range_semitones: float | None
    intensity_sd_db: float | None
    intensity_range_db: float | None


def _safe_round(value: float, digits: int) -> float | None:
    if not math.isfinite(value):
        return None
    return round(value, digits)


def _compute_window_energies(samples: NDArray[np.float64], num_windows: int) -> NDArray[np.float64]:
    window = VAD_LIMITS.window_samples
    energies = np.zeros(num_windows, dtype=np.float64)
    for idx in range(num_windows):
        start = idx * window
        chunk = samples[start : start + window]
        if chunk.shape[0] > 0:
            energies[idx] = float(np.mean(chunk * chunk))
    return energies


def _estimate_snr_db(
    samples: NDArray[np.float64],
    speech_mask: NDArray[np.bool_],
) -> float | None:
    if speech_mask.shape[0] == 0:
        return None
    energies = _compute_window_energies(samples, int(speech_mask.shape[0]))
    speech_energies = energies[speech_mask]
    noise_energies = energies[~speech_mask]
    if (
        speech_energies.shape[0] < SPEECH_FEATURES_LIMITS.min_snr_windows
        or noise_energies.shape[0] < SPEECH_FEATURES_LIMITS.min_snr_windows
    ):
        return None
    median_speech = float(np.median(speech_energies))
    median_noise = float(np.median(noise_energies))
    if median_noise <= SPEECH_FEATURES_LIMITS.min_noise_energy or median_speech <= 0.0:
        return None
    return _safe_round(10.0 * math.log10(median_speech / median_noise), 2)


def _times_in_speech(
    frame_times: NDArray[np.float64],
    speech_mask: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    if speech_mask.shape[0] == 0 or frame_times.shape[0] == 0:
        return np.zeros(frame_times.shape[0], dtype=np.bool_)
    indices = np.clip(
        (frame_times * VAD_LIMITS.sample_rate).astype(np.int64) // VAD_LIMITS.window_samples,
        0,
        speech_mask.shape[0] - 1,
    )
    return speech_mask[indices]


def _extract_pitch_metrics(
    sound: parselmouth.Sound,
    speech_mask: NDArray[np.bool_],
) -> tuple[float, float | None, float | None, float | None]:
    try:
        pitch = sound.to_pitch(
            time_step=SPEECH_FEATURES_LIMITS.pitch_time_step_seconds,
            pitch_floor=SPEECH_FEATURES_LIMITS.pitch_floor_hz,
            pitch_ceiling=SPEECH_FEATURES_LIMITS.pitch_ceiling_hz,
        )
    except parselmouth.PraatError:
        return 0.0, None, None, None

    frame_times = np.asarray(pitch.xs(), dtype=np.float64)
    f0_values = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    in_speech = _times_in_speech(frame_times, speech_mask)
    speech_f0 = f0_values[in_speech]
    if speech_f0.shape[0] == 0:
        return 0.0, None, None, None

    voiced_f0 = speech_f0[np.isfinite(speech_f0) & (speech_f0 > 0.0)]
    voiced_ratio = round(float(voiced_f0.shape[0] / speech_f0.shape[0]), 3)
    if voiced_f0.shape[0] < SPEECH_FEATURES_LIMITS.min_voiced_frames:
        return voiced_ratio, None, None, None

    median_f0 = float(np.median(voiced_f0))
    if median_f0 <= 0.0 or not math.isfinite(median_f0):
        return voiced_ratio, None, None, None

    semitones = SPEECH_FEATURES_LIMITS.semitones_per_octave * np.log2(voiced_f0 / median_f0)
    f0_mean_hz = _safe_round(float(np.mean(voiced_f0)), 2)
    f0_sd_semitones = _safe_round(float(np.std(semitones)), 2)
    p_low = float(np.percentile(semitones, SPEECH_FEATURES_LIMITS.range_low_percentile))
    p_high = float(np.percentile(semitones, SPEECH_FEATURES_LIMITS.range_high_percentile))
    f0_range_semitones = _safe_round(p_high - p_low, 2)
    return voiced_ratio, f0_mean_hz, f0_sd_semitones, f0_range_semitones


def _extract_intensity_metrics(
    sound: parselmouth.Sound,
    speech_mask: NDArray[np.bool_],
) -> tuple[float | None, float | None]:
    try:
        intensity = sound.to_intensity(
            minimum_pitch=SPEECH_FEATURES_LIMITS.pitch_floor_hz,
            time_step=SPEECH_FEATURES_LIMITS.pitch_time_step_seconds,
        )
    except parselmouth.PraatError:
        return None, None

    frame_times = np.asarray(intensity.xs(), dtype=np.float64)
    db_values = np.asarray(intensity.values[0], dtype=np.float64)
    in_speech = _times_in_speech(frame_times, speech_mask)
    speech_db = db_values[in_speech & np.isfinite(db_values)]
    if speech_db.shape[0] < SPEECH_FEATURES_LIMITS.min_intensity_frames:
        return None, None

    intensity_sd_db = _safe_round(float(np.std(speech_db)), 2)
    p_low = float(np.percentile(speech_db, SPEECH_FEATURES_LIMITS.range_low_percentile))
    p_high = float(np.percentile(speech_db, SPEECH_FEATURES_LIMITS.range_high_percentile))
    intensity_range_db = _safe_round(p_high - p_low, 2)
    return intensity_sd_db, intensity_range_db


def extract_acoustic_metrics(
    pcm_bytes: bytes,
    vad_analysis: VadFrameAnalysis,
) -> AcousticMetrics:
    samples_int16 = np.frombuffer(pcm_bytes, dtype="<i2")
    total_samples = int(samples_int16.shape[0])
    if total_samples == 0 or vad_analysis.total_seconds <= 0.0:
        return AcousticMetrics(
            speech_seconds=0.0,
            total_seconds=0.0,
            speech_ratio=0.0,
            snr_db=None,
            clipping_ratio=0.0,
            voiced_ratio=0.0,
            f0_mean_hz=None,
            f0_sd_semitones=None,
            f0_range_semitones=None,
            intensity_sd_db=None,
            intensity_range_db=None,
        )

    speech_ratio = round(vad_analysis.speech_seconds / vad_analysis.total_seconds, 3)
    clipped = (
        np.abs(samples_int16.astype(np.int32)) >= SPEECH_FEATURES_LIMITS.clipping_pcm16_threshold
    )
    clipping_ratio = round(float(np.mean(clipped)), 6)

    samples_float = samples_int16.astype(np.float64) / _PCM16_SCALE
    snr_db = _estimate_snr_db(samples_float, vad_analysis.speech_mask)

    sound = parselmouth.Sound(samples_float, sampling_frequency=float(VAD_LIMITS.sample_rate))
    voiced_ratio, f0_mean_hz, f0_sd_semitones, f0_range_semitones = _extract_pitch_metrics(
        sound,
        vad_analysis.speech_mask,
    )
    intensity_sd_db, intensity_range_db = _extract_intensity_metrics(
        sound,
        vad_analysis.speech_mask,
    )

    return AcousticMetrics(
        speech_seconds=vad_analysis.speech_seconds,
        total_seconds=vad_analysis.total_seconds,
        speech_ratio=speech_ratio,
        snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        voiced_ratio=voiced_ratio,
        f0_mean_hz=f0_mean_hz,
        f0_sd_semitones=f0_sd_semitones,
        f0_range_semitones=f0_range_semitones,
        intensity_sd_db=intensity_sd_db,
        intensity_range_db=intensity_range_db,
    )
