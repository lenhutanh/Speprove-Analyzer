import math
from pathlib import Path

import httpx
import numpy as np
import pytest

from analyzer.audio.audio_decoder import DecodedAudio
from analyzer.audio.audio_type import AudioFormat
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.features.acoustic import extract_acoustic_metrics
from analyzer.features.service import SpeechFeaturesService
from analyzer.main import create_app
from analyzer.vad.model import VadFrameAnalysis, VadModel
from tests.support.keys import generate_ec_p256_pair
from tests.support.runtime_env import capture_analyzer_logs, make_settings
from tests.support.tokens import build_token

_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "silero_vad.onnx"
_WAV_MARKER = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"AUDIO_SECRET_MARKER_XYZ"


def _make_sine_pcm16(freq_hz: float, duration_sec: float, amplitude: float = 0.5) -> bytes:
    sample_count = int(VAD_LIMITS.sample_rate * duration_sec)
    t = np.arange(sample_count, dtype=np.float64) / VAD_LIMITS.sample_rate
    wave_float = amplitude * np.sin(2.0 * math.pi * freq_hz * t)
    clipped = np.clip(wave_float * 32767.0, -32768.0, 32767.0).astype("<i2")
    return clipped.tobytes()


def _make_modulated_pcm16(base_freq_hz: float, duration_sec: float) -> bytes:
    sample_count = int(VAD_LIMITS.sample_rate * duration_sec)
    t = np.arange(sample_count, dtype=np.float64) / VAD_LIMITS.sample_rate
    inst_freq = base_freq_hz * (2.0 ** (0.25 * np.sin(2.0 * math.pi * 2.0 * t)))
    phase = 2.0 * math.pi * np.cumsum(inst_freq) / VAD_LIMITS.sample_rate
    wave_float = 0.5 * np.sin(phase)
    return (wave_float * 32767.0).astype("<i2").tobytes()


def _all_speech_mask(pcm_bytes: bytes) -> VadFrameAnalysis:
    total_samples = len(pcm_bytes) // VAD_LIMITS.sample_width_bytes
    num_windows = (total_samples + VAD_LIMITS.window_samples - 1) // VAD_LIMITS.window_samples
    total_seconds = round(total_samples / VAD_LIMITS.sample_rate, 3)
    return VadFrameAnalysis(
        speech_mask=np.ones(num_windows, dtype=np.bool_),
        total_samples=total_samples,
        speech_seconds=total_seconds,
        total_seconds=total_seconds,
    )


def test_extract_acoustic_metrics_on_200hz_sine_wave() -> None:
    pcm = _make_sine_pcm16(200.0, 1.0, amplitude=0.5)
    metrics = extract_acoustic_metrics(pcm, _all_speech_mask(pcm))

    assert metrics.speech_seconds == 1.0
    assert metrics.total_seconds == 1.0
    assert metrics.speech_ratio == 1.0
    assert metrics.snr_db is None
    assert metrics.clipping_ratio == 0.0
    assert metrics.voiced_ratio > 0.8
    assert metrics.f0_mean_hz is not None
    assert 195.0 <= metrics.f0_mean_hz <= 205.0
    assert metrics.f0_sd_semitones is not None
    assert metrics.f0_sd_semitones < 0.5
    assert metrics.intensity_sd_db is not None
    assert metrics.intensity_range_db is not None


def test_semitone_pitch_metrics_are_octave_invariant() -> None:
    male_pcm = _make_modulated_pcm16(120.0, 1.5)
    female_pcm = _make_modulated_pcm16(240.0, 1.5)

    male = extract_acoustic_metrics(male_pcm, _all_speech_mask(male_pcm))
    female = extract_acoustic_metrics(female_pcm, _all_speech_mask(female_pcm))

    assert male.f0_sd_semitones is not None
    assert female.f0_sd_semitones is not None
    assert male.f0_range_semitones is not None
    assert female.f0_range_semitones is not None
    assert abs(male.f0_sd_semitones - female.f0_sd_semitones) < 0.35
    assert abs(male.f0_range_semitones - female.f0_range_semitones) < 0.7


def test_extract_acoustic_metrics_detects_clipping_and_snr() -> None:
    rng = np.random.default_rng(42)
    noise_samples = (rng.normal(0.0, 0.01, VAD_LIMITS.sample_rate) * 32767.0).astype("<i2")
    speech_pcm = _make_sine_pcm16(200.0, 1.0, amplitude=1.2)
    combined = noise_samples.tobytes() + speech_pcm

    total_samples = len(combined) // VAD_LIMITS.sample_width_bytes
    num_windows = (total_samples + VAD_LIMITS.window_samples - 1) // VAD_LIMITS.window_samples
    half = num_windows // 2
    mask = np.zeros(num_windows, dtype=np.bool_)
    mask[half:] = True

    vad_analysis = VadFrameAnalysis(
        speech_mask=mask,
        total_samples=total_samples,
        speech_seconds=1.0,
        total_seconds=2.0,
    )
    metrics = extract_acoustic_metrics(combined, vad_analysis)

    assert metrics.clipping_ratio > 0.05
    assert metrics.snr_db is not None
    assert metrics.snr_db > 15.0


def test_extract_acoustic_metrics_handles_silence_without_nan() -> None:
    silence = bytes(VAD_LIMITS.sample_rate * VAD_LIMITS.sample_width_bytes)
    num_windows = (
        VAD_LIMITS.sample_rate + VAD_LIMITS.window_samples - 1
    ) // VAD_LIMITS.window_samples
    vad_analysis = VadFrameAnalysis(
        speech_mask=np.zeros(num_windows, dtype=np.bool_),
        total_samples=VAD_LIMITS.sample_rate,
        speech_seconds=0.0,
        total_seconds=1.0,
    )
    metrics = extract_acoustic_metrics(silence, vad_analysis)

    assert metrics.speech_seconds == 0.0
    assert metrics.speech_ratio == 0.0
    assert metrics.snr_db is None
    assert metrics.voiced_ratio == 0.0
    assert metrics.f0_mean_hz is None
    assert metrics.f0_sd_semitones is None
    assert metrics.f0_range_semitones is None
    assert metrics.intensity_sd_db is None
    assert metrics.intensity_range_db is None


@pytest.mark.anyio
async def test_speech_features_route_returns_metrics_and_logs_without_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    settings = make_settings(monkeypatch, pair)
    model = VadModel(str(_MODEL_PATH), intra_op_threads=1)
    model.load()

    pcm_bytes = _make_sine_pcm16(200.0, 0.5, amplitude=0.4)

    async def fake_decoder(
        _audio_bytes: bytes,
        *,
        max_duration_seconds: int,
        timeout_seconds: int,
    ) -> DecodedAudio:
        assert max_duration_seconds == settings.max_audio_duration_seconds
        assert timeout_seconds == settings.decoder_timeout_seconds
        return DecodedAudio(
            pcm_bytes=pcm_bytes,
            audio_format=AudioFormat.WAV,
            exit_code=0,
        )

    service = SpeechFeaturesService(settings, model, decoder=fake_decoder)
    app = create_app(settings, vad_model=model, speech_features_service=service)
    stream = capture_analyzer_logs()
    token = build_token(pair, scope="speech-features")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/speech-features",
            content=_WAV_MARKER,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "X-Request-Id": "req-features-test-001",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
        "speechSeconds",
        "totalSeconds",
        "speechRatio",
        "snrDb",
        "clippingRatio",
        "voicedRatio",
        "f0MeanHz",
        "f0SdSemitones",
        "f0RangeSemitones",
        "intensitySdDb",
        "intensityRangeDb",
        "durationMs",
    }
    assert body["totalSeconds"] == 0.5
    assert isinstance(body["durationMs"], int)
    assert body["durationMs"] >= 0
    assert response.headers["x-request-id"] == "req-features-test-001"

    logs = stream.getvalue()
    assert "speech features measured" in logs
    assert "AUDIO_SECRET_MARKER_XYZ" not in logs


@pytest.mark.anyio
async def test_speech_features_route_enforces_scope_body_limit_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    monkeypatch.setenv("MAX_BODY_BYTES", "1024")
    settings = make_settings(monkeypatch, pair)
    model = VadModel(str(_MODEL_PATH), intra_op_threads=1)
    model.load()

    decoder_called = False

    async def fail_if_called(
        _audio_bytes: bytes,
        *,
        max_duration_seconds: int,
        timeout_seconds: int,
    ) -> DecodedAudio:
        nonlocal decoder_called
        decoder_called = True
        raise AssertionError(f"unexpected call {max_duration_seconds} {timeout_seconds}")

    guarded_app = create_app(
        settings,
        vad_model=model,
        speech_features_service=SpeechFeaturesService(settings, model, decoder=fail_if_called),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=guarded_app),
        base_url="http://test",
    ) as client:
        wrong_scope = await client.post(
            "/v1/speech-features",
            content=_WAV_MARKER,
            headers={"Authorization": f"Bearer {build_token(pair, scope='vad')}"},
        )
        assert wrong_scope.status_code == 403
        assert wrong_scope.json()["errorCode"] == "PERM_001"

        oversized = await client.post(
            "/v1/speech-features",
            content=b"x" * 2048,
            headers={"Authorization": f"Bearer {build_token(pair, scope='speech-features')}"},
        )
        assert oversized.status_code == 413
        assert oversized.json()["errorCode"] == "REQ_003"

    assert decoder_called is False

    async def too_long_decoder(
        _audio_bytes: bytes,
        *,
        max_duration_seconds: int,
        timeout_seconds: int,
    ) -> DecodedAudio:
        raise AppError(ERROR_CODES.AUD_002)

    too_long_app = create_app(
        settings,
        vad_model=model,
        speech_features_service=SpeechFeaturesService(settings, model, decoder=too_long_decoder),
    )
    default_app = create_app(settings, vad_model=model)
    unready_app = create_app(settings, vad_model=VadModel(str(_MODEL_PATH), intra_op_threads=1))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=unready_app),
        base_url="http://test",
    ) as client:
        resp_503 = await client.post(
            "/v1/speech-features",
            content=_WAV_MARKER,
            headers={"Authorization": f"Bearer {build_token(pair, scope='speech-features')}"},
        )
        assert resp_503.status_code == 503
        assert resp_503.json()["errorCode"] == "SYS_004"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=too_long_app),
        base_url="http://test",
    ) as client:
        resp_002 = await client.post(
            "/v1/speech-features",
            content=_WAV_MARKER,
            headers={"Authorization": f"Bearer {build_token(pair, scope='speech-features')}"},
        )
        assert resp_002.status_code == 422
        assert resp_002.json()["errorCode"] == "AUD_002"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=default_app),
        base_url="http://test",
    ) as client:
        resp_001 = await client.post(
            "/v1/speech-features",
            content=b"not-valid-audio",
            headers={"Authorization": f"Bearer {build_token(pair, scope='speech-features')}"},
        )
        assert resp_001.status_code == 422
        assert resp_001.json()["errorCode"] == "AUD_001"
