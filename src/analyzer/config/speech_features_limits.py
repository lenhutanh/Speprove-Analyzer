from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechFeaturesLimits:
    clipping_pcm16_threshold: int = 32760
    min_snr_windows: int = 3
    min_noise_energy: float = 1e-12
    pitch_time_step_seconds: float = 0.01
    pitch_floor_hz: float = 75.0
    pitch_ceiling_hz: float = 500.0
    min_voiced_frames: int = 5
    min_intensity_frames: int = 5
    range_low_percentile: float = 5.0
    range_high_percentile: float = 95.0
    semitones_per_octave: float = 12.0


SPEECH_FEATURES_LIMITS = SpeechFeaturesLimits()
