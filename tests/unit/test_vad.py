from pathlib import Path

import httpx
import pytest

from analyzer.audio.audio_decoder import DecodedAudio
from analyzer.audio.audio_type import AudioFormat
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.main import create_app
from analyzer.vad.model import VadModel
from analyzer.vad.service import VadService
from tests.support.keys import generate_ec_p256_pair
from tests.support.runtime_env import capture_analyzer_logs, make_settings
from tests.support.tokens import build_token

_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "silero_vad.onnx"
_WAV_SAMPLE = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"AUDIO_SECRET_MARKER_XYZ"


def test_vad_model_loads_and_measures_silence() -> None:
    model = VadModel(str(_MODEL_PATH), intra_op_threads=1)
    assert model.is_ready is False

    model.load()
    assert model.is_ready is True

    one_second_silence = bytes(VAD_LIMITS.sample_rate * VAD_LIMITS.sample_width_bytes)
    speech_seconds, total_seconds = model.measure_pcm16(one_second_silence)

    assert total_seconds == 1.0
    assert speech_seconds == 0.0


def test_vad_model_missing_file_raises_and_stays_unready(tmp_path: Path) -> None:
    model = VadModel(str(tmp_path / "missing.onnx"))

    with pytest.raises(FileNotFoundError):
        model.load()

    assert model.is_ready is False


@pytest.mark.anyio
async def test_vad_route_returns_numbers_and_logs_without_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    settings = make_settings(monkeypatch, pair)
    model = VadModel(str(_MODEL_PATH), intra_op_threads=1)
    model.load()

    one_second_silence = bytes(VAD_LIMITS.sample_rate * VAD_LIMITS.sample_width_bytes)

    async def fake_decoder(
        _audio_bytes: bytes,
        *,
        max_duration_seconds: int,
        timeout_seconds: int,
    ) -> DecodedAudio:
        assert max_duration_seconds == settings.max_audio_duration_seconds
        assert timeout_seconds == settings.decoder_timeout_seconds
        return DecodedAudio(
            pcm_bytes=one_second_silence,
            audio_format=AudioFormat.WAV,
            exit_code=0,
        )

    service = VadService(settings, model, decoder=fake_decoder)
    app = create_app(settings, vad_model=model, vad_service=service)
    stream = capture_analyzer_logs()
    token = build_token(pair, scope="vad")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/vad",
            content=_WAV_SAMPLE,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "X-Request-Id": "req-vad-test-001",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["speechSeconds"] == 0.0
    assert body["totalSeconds"] == 1.0
    assert isinstance(body["durationMs"], int)
    assert body["durationMs"] >= 0
    assert response.headers["x-request-id"] == "req-vad-test-001"

    logs = stream.getvalue()
    assert "vad measured" in logs
    assert "AUDIO_SECRET_MARKER_XYZ" not in logs


@pytest.mark.anyio
async def test_vad_route_enforces_scope_and_body_limit_before_decoding(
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

    service = VadService(settings, model, decoder=fail_if_called)
    app = create_app(settings, vad_model=model, vad_service=service)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        wrong_scope = await client.post(
            "/v1/vad",
            content=_WAV_SAMPLE,
            headers={"Authorization": f"Bearer {build_token(pair, scope='other')}"},
        )
        assert wrong_scope.status_code == 403
        assert wrong_scope.json()["errorCode"] == "PERM_001"

        oversized = await client.post(
            "/v1/vad",
            content=b"x" * 2048,
            headers={"Authorization": f"Bearer {build_token(pair, scope='vad')}"},
        )
        assert oversized.status_code == 413
        assert oversized.json()["errorCode"] == "REQ_003"

    assert decoder_called is False


@pytest.mark.anyio
async def test_vad_route_returns_aud_001_aud_002_and_503_when_unready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    settings = make_settings(monkeypatch, pair)
    unready_model = VadModel(str(_MODEL_PATH), intra_op_threads=1)
    unready_app = create_app(settings, vad_model=unready_model)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=unready_app),
        base_url="http://test",
    ) as client:
        unready_resp = await client.post(
            "/v1/vad",
            content=_WAV_SAMPLE,
            headers={"Authorization": f"Bearer {build_token(pair, scope='vad')}"},
        )
        assert unready_resp.status_code == 503
        assert unready_resp.json()["errorCode"] == "SYS_004"

    ready_model = VadModel(str(_MODEL_PATH), intra_op_threads=1)
    ready_model.load()

    async def too_long_decoder(
        _audio_bytes: bytes,
        *,
        max_duration_seconds: int,
        timeout_seconds: int,
    ) -> DecodedAudio:
        raise AppError(ERROR_CODES.AUD_002)

    too_long_app = create_app(
        settings,
        vad_model=ready_model,
        vad_service=VadService(settings, ready_model, decoder=too_long_decoder),
    )
    default_app = create_app(settings, vad_model=ready_model)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=too_long_app),
        base_url="http://test",
    ) as client:
        resp_002 = await client.post(
            "/v1/vad",
            content=_WAV_SAMPLE,
            headers={"Authorization": f"Bearer {build_token(pair, scope='vad')}"},
        )
        assert resp_002.status_code == 422
        assert resp_002.json()["errorCode"] == "AUD_002"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=default_app),
        base_url="http://test",
    ) as client:
        resp_001 = await client.post(
            "/v1/vad",
            content=b"not-valid-audio",
            headers={"Authorization": f"Bearer {build_token(pair, scope='vad')}"},
        )
        assert resp_001.status_code == 422
        assert resp_001.json()["errorCode"] == "AUD_001"
