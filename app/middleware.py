"""Count HTTP body bytes before multipart parsing, including headerless streams."""

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import APIError, error_response


class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_request_bytes: int) -> None:
        self.app = app
        self.max_request_bytes = max_request_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        lengths = [value for name, value in scope["headers"] if name.lower() == b"content-length"]
        if len(lengths) > 1 or (lengths and not lengths[0].isdigit()):
            response = error_response(400, "invalid_request", "Content-Length 无效或重复。")
            await response(scope, receive, send)
            return
        length = (lengths[0].lstrip(b"0") or b"0") if lengths else b"0"
        limit = str(self.max_request_bytes).encode("ascii")
        if len(length) > len(limit) or (len(length) == len(limit) and length > limit):
            response = error_response(413, "request_too_large", "请求体超过当前配置的字节数上限。")
            await response(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_request_bytes:
                    # HTTPException survives FastAPI's body-error wrapping; Starlette
                    # closes partial multipart files when its input stream raises.
                    raise APIError(413, "request_too_large", "请求体超过当前配置的字节数上限。")
            return message

        await self.app(scope, limited_receive, send)
