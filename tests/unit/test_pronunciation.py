import hashlib
import json
import math
import shutil
from pathlib import Path

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from analyzer.audio.audio_decoder import DecodedAudio
from analyzer.audio.audio_type import AudioFormat
from analyzer.config.pronunciation_limits import (
    PRONUNCIATION_LIMITS,
    EditOp,
    PronunciationAccent,
)
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.lifecycle.readiness import ReadinessRegistry
from analyzer.main import create_app
from analyzer.pronunciation.ctc_gop import (
    _ctc_forward,
    _extended_states,
    _skip_mask,
    align_phones_nw,
    compute_gop_sa,
    compute_gop_sf,
    compute_npvi_vowel,
    ctc_viterbi_align,
    greedy_decode_phones,
    score_pronunciation,
)
from analyzer.pronunciation.g2p import (
    CanonicalPhone,
    CanonicalPronunciation,
    CanonicalWord,
    EspeakG2P,
    is_vowel_phone,
    normalize_ipa_to_vocab,
    run_espeak_batch,
    tokenize_reference_words,
)
from analyzer.pronunciation.model import (
    PronunciationModel,
    load_vocab,
    normalize_waveform,
    plan_vad_chunks,
    verify_file_sha256,
)
from analyzer.pronunciation.multipart import parse_pronunciation_multipart
from analyzer.pronunciation.service import PronunciationService
from analyzer.vad.model import VadFrameAnalysis, VadModel
from tests.support.keys import generate_ec_p256_pair
from tests.support.runtime_env import capture_analyzer_logs, make_settings
from tests.support.tokens import build_token

_ROOT = Path(__file__).resolve().parent.parent.parent
_VOCAB_PATH = _ROOT / "models" / "wav2vec2_vocab.json"
_WAV_MARKER = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"AUDIO_SECRET_PRON_XYZ"


def _build_multipart(
    boundary: str,
    audio: bytes | None,
    reference_text: str | None,
) -> tuple[str, bytes]:
    chunks: list[bytes] = []
    if audio is not None:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="audio"; filename="speech.wav"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n".encode("ascii")
            + audio
            + b"\r\n"
        )
    if reference_text is not None:
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="referenceText"\r\n\r\n'.encode(
                "ascii"
            )
            + reference_text.encode("utf-8")
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def _synthetic_log_probs(
    sequence: list[int],
    vocab_size: int,
    frames_per_phone: int = 5,
    peak_prob: float = 0.92,
) -> NDArray[np.float32]:
    total_frames = len(sequence) * frames_per_phone + 2
    probs = np.full(
        (total_frames, vocab_size), (1.0 - peak_prob) / max(1, vocab_size - 1), dtype=np.float64
    )
    probs[0, :] = (1.0 - peak_prob) / max(1, vocab_size - 1)
    probs[0, 0] = peak_prob
    for idx, token_id in enumerate(sequence):
        start = 1 + idx * frames_per_phone
        for offset in range(frames_per_phone):
            frame = start + offset
            probs[frame, :] = (1.0 - peak_prob) / max(1, vocab_size - 1)
            probs[frame, token_id if offset == 1 else 0] = peak_prob
    probs[-1, :] = (1.0 - peak_prob) / max(1, vocab_size - 1)
    probs[-1, 0] = peak_prob
    return np.log(probs).astype(np.float32)


class _FakeOnnxSession:
    def __init__(self, vocab_size: int, active_tokens: list[int]) -> None:
        self._vocab_size = vocab_size
        self._active_tokens = active_tokens
        self.calls: list[int] = []

    def get_inputs(self) -> list[object]:
        return []

    def get_outputs(self) -> list[object]:
        return []

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, NDArray[np.float32]],
    ) -> list[NDArray[np.float32]]:
        wave = next(iter(input_feed.values()))
        num_samples = int(wave.shape[-1])
        self.calls.append(num_samples)
        num_frames = max(4, num_samples // 320)
        logits = np.full((1, num_frames, self._vocab_size), -6.0, dtype=np.float32)
        logits[0, :, 0] = 3.0
        for idx, token_id in enumerate(self._active_tokens):
            frame = min(
                num_frames - 1,
                1 + idx * max(1, (num_frames - 2) // max(1, len(self._active_tokens))),
            )
            logits[0, frame, 0] = -4.0
            logits[0, frame, token_id] = 6.0
        return [logits]


class _FakeVadModel(VadModel):
    def __init__(self) -> None:
        super().__init__(model_path="unused.onnx")
        self._ready = True

    @property
    def is_ready(self) -> bool:
        return self._ready

    def analyze_pcm16(self, pcm_bytes: bytes) -> VadFrameAnalysis:
        total_samples = len(pcm_bytes) // VAD_LIMITS.sample_width_bytes
        num_windows = max(
            1, (total_samples + VAD_LIMITS.window_samples - 1) // VAD_LIMITS.window_samples
        )
        total_seconds = round(total_samples / VAD_LIMITS.sample_rate, 3)
        return VadFrameAnalysis(
            speech_mask=np.ones(num_windows, dtype=np.bool_),
            total_samples=total_samples,
            speech_seconds=total_seconds,
            total_seconds=total_seconds,
        )


def _make_fake_pronunciation_model(active_tokens: list[int]) -> PronunciationModel:
    vocab, id_to_token, blank_id, special_ids = load_vocab(_VOCAB_PATH)
    model = PronunciationModel(
        model_path="models/wav2vec2-xlsr53-espeak-int8-v1.onnx",
        vocab_path=str(_VOCAB_PATH),
    )
    model._vocab = vocab
    model._id_to_token = id_to_token
    model._blank_id = blank_id
    model._special_token_ids = special_ids
    model._session = _FakeOnnxSession(vocab_size=len(vocab), active_tokens=active_tokens)
    model._ready = True
    return model


def test_parse_pronunciation_multipart_valid_and_invalid() -> None:
    content_type, body = _build_multipart("testbound123", _WAV_MARKER, "  Hello world  ")
    upload = parse_pronunciation_multipart(content_type, body)
    assert upload.audio_bytes == _WAV_MARKER
    assert upload.reference_text == "Hello world"

    with pytest.raises(AppError) as missing_ct:
        parse_pronunciation_multipart("application/octet-stream", body)
    assert missing_ct.value.error_code == ERROR_CODES.REQ_001

    ct_no_text, body_no_text = _build_multipart("testbound123", _WAV_MARKER, None)
    with pytest.raises(AppError) as missing_text:
        parse_pronunciation_multipart(ct_no_text, body_no_text)
    assert missing_text.value.error_code == ERROR_CODES.REQ_001

    ct_punct, body_punct = _build_multipart("testbound123", _WAV_MARKER, "...")
    with pytest.raises(AppError) as punct_only:
        parse_pronunciation_multipart(ct_punct, body_punct)
    assert punct_only.value.error_code == ERROR_CODES.REQ_001

    ct_long, body_long = _build_multipart(
        "testbound123",
        _WAV_MARKER,
        "a" * (PRONUNCIATION_LIMITS.max_reference_text_chars + 1),
    )
    with pytest.raises(AppError) as too_long:
        parse_pronunciation_multipart(ct_long, body_long)
    assert too_long.value.error_code == ERROR_CODES.REQ_001


def test_g2p_normalization_and_vowel_tagging() -> None:
    vocab, _, _, _ = load_vocab(_VOCAB_PATH)
    assert tokenize_reference_words("Hello, I'm fine! 123") == ["Hello", "I'm", "fine", "123"]
    tokens = normalize_ipa_to_vocab("hə\u02c8loʊ", vocab)
    assert tokens == ["h", "ə", "l", "oʊ"]
    assert not is_vowel_phone("h")
    assert is_vowel_phone("ə")
    assert is_vowel_phone("oʊ")


@pytest.mark.anyio
async def test_espeak_g2p_batches_per_accent() -> None:
    vocab, _, _, _ = load_vocab(_VOCAB_PATH)
    calls: list[tuple[list[str], str]] = []

    async def fake_runner(words: list[str], accent: str, timeout: int) -> list[str]:
        calls.append((words, accent))
        if accent == "en-us":
            return ["hə\u02c8loʊ", "k\u0251\u02d0ɹ"]
        return ["hə\u02c8ləʊ", "k\u0251\u02d0"]

    g2p = EspeakG2P(timeout_seconds=5, runner=fake_runner)
    candidates = await g2p.phonemize("hello car", vocab)
    assert len(calls) == 2
    assert [c.accent for c in candidates] == [PronunciationAccent.EN_US, PronunciationAccent.EN_GB]
    assert candidates[0].words[1].expected_ipa == "k\u0251\u02d0ɹ"
    assert candidates[1].words[1].expected_ipa == "k\u0251\u02d0"


@pytest.mark.anyio
async def test_espeak_real_subprocess_when_available() -> None:
    if shutil.which("espeak-ng") is None:
        pytest.skip("espeak-ng not installed on host")
    vocab, _, _, _ = load_vocab(_VOCAB_PATH)
    us_lines = await run_espeak_batch(["I", "have", "a", "car", "that", "it", "likes"], "en-us", 5)
    gb_lines = await run_espeak_batch(["hello", "car"], "en-gb", 5)
    assert len(us_lines) == 7
    assert len(gb_lines) == 2
    assert normalize_ipa_to_vocab(us_lines[2], vocab) in (["ɐ"], ["ə"])
    assert len(normalize_ipa_to_vocab(gb_lines[1], vocab)) >= 2


def test_separated_ipa_never_merges_neighbouring_phones() -> None:
    vocab, _, _, _ = load_vocab(_VOCAB_PATH)
    assert "ju" in vocab
    assert "ts" in vocab
    assert normalize_ipa_to_vocab("j_\u02c8u\u02d0", vocab) == ["j", "u\u02d0"]
    assert normalize_ipa_to_vocab("k_\u02c8æ_t_s", vocab) == ["k", "æ", "t", "s"]


@pytest.mark.anyio
@pytest.mark.parametrize("voice", ["en-us", "en-gb"])
async def test_espeak_phone_boundaries_are_kept_when_available(voice: str) -> None:
    if shutil.which("espeak-ng") is None:
        pytest.skip("espeak-ng not installed on host")
    vocab, _, _, _ = load_vocab(_VOCAB_PATH)
    words = ["do", "you", "like", "cats", "and", "museums", "in", "america", "continue", "it"]
    lines = await run_espeak_batch(words, voice, 5)
    assert len(lines) == len(words)
    for line in lines:
        marked = [part.strip("\u02c8\u02cc") for part in line.split("_") if part]
        assert normalize_ipa_to_vocab(line, vocab) == marked
    assert normalize_ipa_to_vocab(lines[1], vocab)[0] == "j"
    assert normalize_ipa_to_vocab(lines[3], vocab)[-2:] == ["t", "s"]


def test_ctc_gop_sf_clean_vs_substituted_and_windowed() -> None:
    vocab, id_to_token, blank_id, special_ids = load_vocab(_VOCAB_PATH)
    target = [vocab["h"], vocab["ə"], vocab["l"], vocab["oʊ"]]
    clean_lp = _synthetic_log_probs(
        target, vocab_size=len(vocab), frames_per_phone=6, peak_prob=0.95
    )

    clean_scores, _ = compute_gop_sf(
        clean_lp, target, blank_id=blank_id, special_token_ids=special_ids
    )
    assert len(clean_scores) == len(target)
    assert all(math.isfinite(s) and -0.2 <= s <= 0.0 for s in clean_scores)

    wrong = [vocab["h"], vocab["æ"], vocab["l"], vocab["oʊ"]]
    wrong_scores, _ = compute_gop_sf(
        clean_lp, wrong, blank_id=blank_id, special_token_ids=special_ids
    )
    assert wrong_scores[1] < clean_scores[1] - 2.0

    deleted_audio_lp = _synthetic_log_probs(
        [vocab["h"], vocab["l"], vocab["oʊ"]],
        vocab_size=len(vocab),
        frames_per_phone=6,
        peak_prob=0.95,
    )
    deleted_scores, _ = compute_gop_sf(
        deleted_audio_lp, target, blank_id=blank_id, special_token_ids=special_ids
    )
    assert deleted_scores[1] < clean_scores[1] - 2.0
    assert deleted_scores[1] < deleted_scores[0] - 2.0

    rng = np.random.default_rng(7)
    small_logits = rng.normal(size=(14, 6))
    small_lp_f64 = small_logits - np.log(np.sum(np.exp(small_logits), axis=1, keepdims=True))
    small_lp = small_lp_f64.astype(np.float32)
    small_seq = [1, 2, 1, 1, 3]
    fast_raw, _ = compute_gop_sf(
        small_lp,
        small_seq,
        blank_id=0,
        special_token_ids=frozenset({0}),
        normalize_by_occ=False,
    )

    def _bf_ll(seq: list[int]) -> float:
        if not seq:
            return float(np.sum(small_lp.astype(np.float64)[:, 0]))
        ext = _extended_states(seq, 0)
        alpha = _ctc_forward(small_lp.astype(np.float64), ext, _skip_mask(ext))
        return float(np.logaddexp(alpha[-1, -1], alpha[-1, -2]))

    canon_ll = _bf_ll(small_seq)
    for idx in range(len(small_seq)):
        alts = [_bf_ll(small_seq[:idx] + small_seq[idx + 1 :])]
        for tok in range(1, 6):
            alts.append(_bf_ll([*small_seq[:idx], tok, *small_seq[idx + 1 :]]))
        peak = max(alts)
        denom = peak + math.log(sum(math.exp(v - peak) for v in alts))
        expected = max(PRONUNCIATION_LIMITS.min_gop, min(0.0, canon_ll - denom))
        assert abs(fast_raw[idx] - expected) < 1e-6

    spans = ctc_viterbi_align(clean_lp, target, blank_id=blank_id)
    sa_scores = compute_gop_sa(
        clean_lp, target, spans, blank_id=blank_id, special_token_ids=special_ids
    )
    assert len(sa_scores) == len(target)
    assert all(math.isfinite(s) for s in sa_scores)

    decoded = greedy_decode_phones(
        clean_lp, id_to_token, blank_id=blank_id, special_token_ids=special_ids
    )
    assert decoded == ["h", "ə", "l", "oʊ"]
    aligned_sub, has_ins_sub = align_phones_nw(["h", "æ", "l", "oʊ"], decoded)
    assert not has_ins_sub
    assert aligned_sub == [
        (EditOp.MATCH, "h"),
        (EditOp.SUBSTITUTION, "ə"),
        (EditOp.MATCH, "l"),
        (EditOp.MATCH, "oʊ"),
    ]
    aligned_ins, has_ins = align_phones_nw(["h", "ə", "oʊ"], decoded)
    assert has_ins
    assert aligned_ins == [
        (EditOp.MATCH, "h"),
        (EditOp.MATCH, "ə"),
        (EditOp.MATCH, "oʊ"),
    ]

    long_target = [vocab["h"], vocab["ə"], vocab["l"], vocab["oʊ"]] * 45
    long_lp = _synthetic_log_probs(
        long_target, vocab_size=len(vocab), frames_per_phone=9, peak_prob=0.9
    )
    assert long_lp.shape[0] > PRONUNCIATION_LIMITS.gop_window_max_frames
    long_scores, _ = compute_gop_sf(
        long_lp, long_target, blank_id=blank_id, special_token_ids=special_ids
    )
    assert len(long_scores) == len(long_target)
    assert all(math.isfinite(s) and PRONUNCIATION_LIMITS.min_gop <= s <= 0.0 for s in long_scores)


def test_dual_accent_selection_and_npvi_vowel() -> None:
    vocab, id_to_token, blank_id, special_ids = load_vocab(_VOCAB_PATH)
    gb_tokens = [vocab["k"], vocab["\u0251\u02d0"]]
    log_probs = _synthetic_log_probs(
        gb_tokens, vocab_size=len(vocab), frames_per_phone=6, peak_prob=0.95
    )

    us_cand = CanonicalPronunciation(
        accent=PronunciationAccent.EN_US,
        words=(
            CanonicalWord(
                word_index=0,
                word="car",
                phones=(
                    CanonicalPhone("k", vocab["k"], False),
                    CanonicalPhone("\u0251\u02d0ɹ", vocab["\u0251\u02d0ɹ"], True),
                ),
            ),
        ),
    )
    gb_cand = CanonicalPronunciation(
        accent=PronunciationAccent.EN_GB,
        words=(
            CanonicalWord(
                word_index=0,
                word="car",
                phones=(
                    CanonicalPhone("k", vocab["k"], False),
                    CanonicalPhone("\u0251\u02d0", vocab["\u0251\u02d0"], True),
                ),
            ),
        ),
    )
    analysis = score_pronunciation(
        log_probs=log_probs,
        candidates=[us_cand, gb_cand],
        id_to_token=id_to_token,
        audio_duration=1.0,
        speech_duration=0.8,
        blank_id=blank_id,
        special_token_ids=special_ids,
        model_name="wav2vec2-xlsr53-espeak-int8-v1",
    )
    assert analysis.accent_matched == PronunciationAccent.EN_GB
    assert analysis.model_name == "wav2vec2-xlsr53-espeak-int8-v1"
    assert analysis.npvi_vowel is None
    assert compute_npvi_vowel([0.1, 0.1, 0.1]) == 0.0
    assert compute_npvi_vowel([0.1, 0.3]) == 100.0
    assert compute_npvi_vowel([0.1]) is None


def test_model_sha256_and_vad_chunking(tmp_path: Path) -> None:
    artifact = tmp_path / "model.onnx"
    payload = b"dummy-onnx-weights"
    artifact.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    lock = tmp_path / "model.onnx.sha256"
    lock.write_text(f"{digest}  model.onnx\n", encoding="utf-8")
    verify_file_sha256(artifact, lock)

    bad_lock = tmp_path / "bad.sha256"
    bad_lock.write_text("0" * 64 + "  model.onnx\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_file_sha256(artifact, bad_lock)

    normed = normalize_waveform(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert abs(float(np.mean(normed))) < 1e-5

    total_samples = 45 * PRONUNCIATION_LIMITS.sample_rate
    num_windows = (total_samples + VAD_LIMITS.window_samples - 1) // VAD_LIMITS.window_samples
    mask = np.ones(num_windows, dtype=np.bool_)
    mask[500:520] = False
    mask[1050:1070] = False
    chunks = plan_vad_chunks(total_samples, mask)
    assert len(chunks) >= 3
    assert chunks[0][0] == 0
    assert chunks[-1][1] == total_samples
    for s, e in chunks:
        assert e - s <= int(
            PRONUNCIATION_LIMITS.max_chunk_seconds * PRONUNCIATION_LIMITS.sample_rate
        )

    vocab, _, _, _ = load_vocab(_VOCAB_PATH)
    model = _make_fake_pronunciation_model([vocab["h"], vocab["ə"]])
    pcm = bytes(total_samples * PRONUNCIATION_LIMITS.sample_width_bytes)
    vad = VadFrameAnalysis(
        speech_mask=mask, total_samples=total_samples, speech_seconds=40.0, total_seconds=45.0
    )
    stitched = model.infer_pcm16(pcm, vad)
    assert stitched.shape[1] == len(vocab)
    assert stitched.shape[0] > 100
    assert isinstance(model._session, _FakeOnnxSession)
    assert len(model._session.calls) == len(chunks)


@pytest.mark.anyio
async def test_pronunciation_route_unloaded_returns_503_while_ready_is_200(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    settings = make_settings(monkeypatch, pair)
    readiness = ReadinessRegistry()
    readiness.mark_started()
    vad_model = _FakeVadModel()
    unloaded = PronunciationModel(model_path=None, vocab_path=str(_VOCAB_PATH))
    app = create_app(
        settings,
        readiness=readiness,
        vad_model=vad_model,
        pronunciation_model=unloaded,
    )
    token = build_token(pair, scope="pronunciation")
    content_type, body = _build_multipart("b1", _WAV_MARKER, "hello")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        ready = await client.get("/ready")
        assert ready.status_code == 200
        resp = await client.post(
            "/v1/pronunciation",
            headers={"Authorization": f"Bearer {token}", "Content-Type": content_type},
            content=body,
        )
        assert resp.status_code == 503
        assert resp.json()["errorCode"] == "SYS_004"


@pytest.mark.anyio
async def test_pronunciation_route_success_auth_and_error_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = generate_ec_p256_pair("key-1")
    settings = make_settings(monkeypatch, pair)
    vocab, _, _, _ = load_vocab(_VOCAB_PATH)
    vad_model = _FakeVadModel()
    pron_model = _make_fake_pronunciation_model([vocab["h"], vocab["ə"], vocab["l"], vocab["oʊ"]])

    async def fake_decoder(audio_bytes: bytes, **_kwargs: object) -> DecodedAudio:
        if audio_bytes == b"bad":
            raise AppError(ERROR_CODES.AUD_001)
        if audio_bytes == b"long":
            raise AppError(ERROR_CODES.AUD_002)
        pcm = bytes(PRONUNCIATION_LIMITS.sample_rate * PRONUNCIATION_LIMITS.sample_width_bytes)
        return DecodedAudio(pcm_bytes=pcm, audio_format=AudioFormat.WAV, exit_code=0)

    async def fake_espeak(words: list[str], accent: str, timeout: int) -> list[str]:
        return ["hə\u02c8loʊ" if accent == "en-us" else "hə\u02c8ləʊ" for _ in words]

    service = PronunciationService(
        settings=settings,
        vad_model=vad_model,
        pronunciation_model=pron_model,
        g2p=EspeakG2P(timeout_seconds=5, runner=fake_espeak),
        decoder=fake_decoder,
    )
    app = create_app(
        settings,
        vad_model=vad_model,
        pronunciation_model=pron_model,
        pronunciation_service=service,
    )
    log_stream = capture_analyzer_logs()
    good_token = build_token(pair, scope="pronunciation")
    wrong_scope_token = build_token(pair, scope="vad")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        ct, body = _build_multipart("bound42", _WAV_MARKER, "hello SECRETTRANSCRIPT")
        ok = await client.post(
            "/v1/pronunciation",
            headers={"Authorization": f"Bearer {good_token}", "Content-Type": ct},
            content=body,
        )
        assert ok.status_code == 200
        payload = ok.json()
        assert payload["modelName"] == "wav2vec2-xlsr53-espeak-int8-v1"
        assert payload["accentMatched"] in ("EN_US", "EN_GB")
        assert payload["audioDuration"] == 1.0
        assert len(payload["words"]) == 2
        assert payload["words"][0]["word"] == "hello"
        assert payload["words"][0]["editOp"] in ("MATCH", "SUBSTITUTION", "DELETION", "INSERTION")
        assert len(payload["words"][0]["phonemes"]) == 4
        assert isinstance(payload["durationMs"], int)

        logs = log_stream.getvalue()
        assert "AUDIO_SECRET_PRON_XYZ" not in logs
        assert "SECRETTRANSCRIPT" not in logs

        forbidden = await client.post(
            "/v1/pronunciation",
            headers={"Authorization": f"Bearer {wrong_scope_token}", "Content-Type": ct},
            content=body,
        )
        assert forbidden.status_code == 403
        assert forbidden.json()["errorCode"] == "PERM_001"

        ct_bad, body_bad = _build_multipart("bound42", b"bad", "hello")
        unreadable = await client.post(
            "/v1/pronunciation",
            headers={"Authorization": f"Bearer {good_token}", "Content-Type": ct_bad},
            content=body_bad,
        )
        assert unreadable.status_code == 422
        assert unreadable.json()["errorCode"] == "AUD_001"

        ct_long, body_long = _build_multipart("bound42", b"long", "hello")
        too_long = await client.post(
            "/v1/pronunciation",
            headers={"Authorization": f"Bearer {good_token}", "Content-Type": ct_long},
            content=body_long,
        )
        assert too_long.status_code == 422
        assert too_long.json()["errorCode"] == "AUD_002"

        missing = await client.post(
            "/v1/pronunciation",
            headers={"Authorization": f"Bearer {good_token}", "Content-Type": "application/json"},
            content=json.dumps({"hello": "world"}),
        )
        assert missing.status_code == 422
        assert missing.json()["errorCode"] == "REQ_001"
