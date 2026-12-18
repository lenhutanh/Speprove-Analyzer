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
| `SYS_001` | 500 | Unexpected error |
| `SYS_004` | 503 | Service not ready, request timed out, or concurrency limit exceeded (`Retry-After`) |
