# API Conventions

## 1. Request Headers

- `Authorization: Bearer <token>` on all protected routes (`/health` and `/ready` require no token).
- `X-Request-Id`: echoed when matching `^[\w.-]{8,64}$`, otherwise generated.

## 2. Token Claims Required from `speprove-be`

- Header: `alg: ES256`, `typ: at+jwt`, `kid: <configured key id>`.
- Payload: `iss`, `aud`, `exp`, `iat`, `jti`, and space-separated `scope` matching the route's required scope.
- Lifetime: `exp - iat <= JWT_MAX_AGE_SECONDS` (default `60`).

## 3. Error Response Body

All error responses return JSON with the same four fields as `speprove-be`:

```json
{
  "success": false,
  "message": "Invalid token",
  "errorCode": "AUTH_003",
  "requestId": "..."
}
```

## 4. Error Codes

| Code | Status | Meaning |
| :--- | :--- | :--- |
| `REQ_001` | 422 | Request validation failed |
| `REQ_003` | 413 | Request body exceeds `MAX_BODY_BYTES` |
| `AUTH_007` | 401 | Bearer token missing or malformed |
| `AUTH_003` | 401 | Token invalid (signature, claims, `typ`, age, `kid`) |
| `PERM_001` | 403 | Required `scope` missing |
| `RES_001` | 404 | Route not found |
| `AUD_001` | 422 | Audio is empty, corrupt, unsupported type, or cannot be decoded |
| `AUD_002` | 422 | Decoded audio exceeds `MAX_AUDIO_DURATION_SECONDS` |
| `SYS_001` | 500 | Unexpected error |
| `SYS_004` | 503 | Service not ready, request timed out, or concurrency limit exceeded (`Retry-After`) |

## 5. Routes

### `POST /v1/vad`

- Required scope: `vad`.
- Request body: raw audio bytes (up to `MAX_BODY_BYTES`). `Content-Type` is ignored; format is detected from magic bytes (`wav`, `ogg`, `mp3`, `mp4`, `webm`).
- `200` response:

```json
{
  "speechSeconds": 4.16,
  "totalSeconds": 6.4,
  "durationMs": 38
}
```

### `POST /v1/speech-features`

- Required scope: `speech-features`.
- Request body: raw audio bytes (up to `MAX_BODY_BYTES`). `Content-Type` is ignored; format is detected from magic bytes (`wav`, `ogg`, `mp3`, `mp4`, `webm`).
- `200` response (nullable fields return `null` when insufficient valid frames exist; never `NaN` or `Infinity`):

```json
{
  "speechSeconds": 42.56,
  "totalSeconds": 55.2,
  "speechRatio": 0.771,
  "snrDb": 18.4,
  "clippingRatio": 0.0002,
  "voicedRatio": 0.642,
  "f0MeanHz": 172.3,
  "f0SdSemitones": 2.85,
  "f0RangeSemitones": 9.8,
  "intensitySdDb": 5.4,
  "intensityRangeDb": 18.2,
  "durationMs": 215
}
```

### `POST /v1/pronunciation`

- Required scope: `pronunciation`.
- Request body: `multipart/form-data` (total body up to `MAX_BODY_BYTES`), parsed strictly in memory with zero temp files:
  - `audio`: raw audio bytes in any accepted format (`wav`, `ogg`, `mp3`, `mp4`, `webm`).
  - `referenceText`: UTF-8 string (`1..4000` chars after trim, containing at least one letter or digit).
- Returns `503` (`SYS_004`) when `PRONUNCIATION_MODEL_PATH` is not configured or not ready.
- `200` response (raw deterministic measurements only; `npviVowel` is `null` when fewer than 2 vowel segments exist):

```json
{
  "modelName": "wav2vec2-xlsr53-espeak-int8-v1",
  "accentMatched": "EN_US",
  "audioDuration": 6.4,
  "speechDuration": 4.16,
  "gopMean": -0.84,
  "gopStd": 0.62,
  "npviVowel": 58.4,
  "words": [
    {
      "wordIndex": 0,
      "word": "hello",
      "offset": 0.24,
      "duration": 0.42,
      "gopMean": -0.45,
      "expectedIpa": "həloʊ",
      "spokenIpa": "həloʊ",
      "editOp": "MATCH",
      "phonemes": [
        {
          "symbol": "h",
          "expectedIpa": "h",
          "spokenIpa": "h",
          "gop": -0.21,
          "editOp": "MATCH",
          "isVowel": false,
          "offset": 0.24,
          "duration": 0.08
        }
      ]
    }
  ],
  "durationMs": 412
}
```
