from fastapi import Request


async def read_limited_body(request: Request) -> bytes:
    buffer = bytearray()
    async for chunk in request.stream():
        buffer.extend(chunk)
    return bytes(buffer)
