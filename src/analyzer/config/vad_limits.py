from dataclasses import dataclass


@dataclass(frozen=True)
class VadLimits:
    sample_rate: int = 16000
    sample_width_bytes: int = 2
    window_samples: int = 512
    context_samples: int = 64
    speech_threshold: float = 0.5
    stderr_log_max_chars: int = 512


VAD_LIMITS = VadLimits()
