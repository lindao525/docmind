"""Bounded SSE framing for DashScope's native protocol (not OpenAI SSE)."""

import codecs
import json
from dataclasses import dataclass

from app.generation.prompt import GenerationError


@dataclass(frozen=True)
class NativeEvent:
    event: str
    data: str
    http_status: int | None


class NativeSSEDecoder:
    """Incrementally decode strict UTF-8, CR/LF framing and multiline data.

    Bounds apply before JSON parsing, including comments and empty heartbeat frames.
    EOF never dispatches an unterminated frame; callers must also require a terminal
    native result. Unknown SSE fields are harmless; native event names are checked
    by the generation adapter.
    """

    def __init__(
        self,
        *,
        max_bytes=1048576,
        max_line_bytes=65536,
        max_frame_bytes=131072,
        max_frames=8192,
    ):
        self.max_bytes = max_bytes
        self.max_line_bytes = max_line_bytes
        self.max_frame_bytes = max_frame_bytes
        self.max_frames = max_frames
        # Surrogateescape lets the valid prefix be dispatched before an invalid
        # trailing byte raises; already observed terminal usage is then retained.
        # Escaped surrogate bytes themselves are rejected immediately below.
        self._decoder = codecs.getincrementaldecoder("utf-8-sig")("surrogateescape")
        self._line = []
        self._line_bytes = self._frame_bytes = self._bytes = self._frames = 0
        self._pending_cr = False
        self._event = "message"
        self._data = []
        self._status = None

    @staticmethod
    def _error():
        return GenerationError("generation_stream_protocol", "模型流式响应格式无效或超过上限。")

    def feed(self, part: bytes):
        self._bytes += len(part)
        if self._bytes > self.max_bytes:
            raise self._error()
        try:
            text = self._decoder.decode(part)
        except UnicodeError as exc:
            raise self._error() from exc
        # Work character by character so CRLF split across chunks is one newline,
        # and a large chunk cannot bypass the per-line bound.
        for char in text:
            if 0xDC80 <= ord(char) <= 0xDCFF:
                raise self._error()
            if self._pending_cr:
                self._pending_cr = False
                if char == "\n":
                    continue
            if char in "\r\n":
                event = self._finish_line()
                if event is not None:
                    yield event
                self._pending_cr = char == "\r"
            else:
                self._line.append(char)
                self._line_bytes += len(char.encode("utf-8"))
                if self._line_bytes > self.max_line_bytes:
                    raise self._error()

    def _finish_line(self):
        line = "".join(self._line)
        self._line = []
        self._frame_bytes += self._line_bytes + 1
        self._line_bytes = 0
        if self._frame_bytes > self.max_frame_bytes:
            raise self._error()
        if not line:
            self._frames += 1
            if self._frames > self.max_frames:
                raise self._error()
            event = (
                NativeEvent(self._event, "\n".join(self._data), self._status)
                if self._data
                else None
            )
            self._event, self._data, self._status = "message", [], None
            self._frame_bytes = 0
            return event
        if line.startswith(":"):
            comment = line[1:].strip()
            if comment.startswith("HTTP_STATUS/"):
                value = comment.removeprefix("HTTP_STATUS/")
                if not value.isascii() or not value.isdigit() or len(value) != 3:
                    raise self._error()
                status = int(value)
                if self._status is not None or not 100 <= status <= 599:
                    raise self._error()
                self._status = status
            return None
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "event":
            if self._event != "message" or not value:
                raise self._error()
            self._event = value
        elif field == "data":
            self._data.append(value)
        elif field == "status":
            # DashScope's native SDK also uses a custom SSE status field.
            if not value.isascii() or not value.isdigit() or len(value) != 3:
                raise self._error()
            status = int(value)
            if not 100 <= status <= 599 or self._status not in (None, status):
                raise self._error()
            self._status = status
        return None

    def finish(self) -> None:
        try:
            if self._decoder.decode(b"", final=True):
                raise self._error()
        except UnicodeError as exc:
            raise self._error() from exc
        if self._line or self._frame_bytes or self._data:
            raise self._error()


class DraftAnswerExtractor:
    """Extract only a top-level JSON ``answer`` string from incremental content.

    This is a draft projection, never a replacement for final schema, citation or
    support validation. Escape sequences and UTF-16 surrogate pairs are held until
    complete, so a frame cannot expose JSON syntax, claims, or partial codepoints.
    """

    def __init__(self):
        self._bytes = 0
        self._depth = 0
        self._in_string = self._escaped = False
        self._expect_key = self._expect_value = False
        self._key = self._role = None
        self._raw = ""
        self._answer_raw = ""
        self._decoded = ""
        self._seen_answer = False

    @staticmethod
    def _error():
        return GenerationError("generation_invalid_output", "模型草稿 JSON 字符串无效。")

    def feed(self, part: str) -> str:
        try:
            self._bytes += len(part.encode("utf-8"))
        except UnicodeError as exc:
            raise self._error() from exc
        if self._bytes > 262144:
            raise self._error()
        for char in part:
            if self._in_string:
                if char == '"' and not self._escaped:
                    self._in_string = False
                    if self._role == "key":
                        try:
                            self._key = json.loads('"' + self._raw + '"')
                        except ValueError as exc:
                            raise self._error() from exc
                        self._expect_key = False
                    elif self._role == "answer":
                        self._answer_raw = self._raw
                        self._expect_value = False
                    continue
                self._raw += char
                if self._role == "answer":
                    self._answer_raw = self._raw
                if ord(char) < 32:
                    raise self._error()
                self._escaped = not self._escaped if char == "\\" else False
                continue
            if char == '"':
                self._in_string, self._escaped, self._raw = True, False, ""
                self._role = "other"
                if self._depth == 1 and self._expect_key:
                    self._role = "key"
                elif self._depth == 1 and self._expect_value and self._key == "answer":
                    if self._seen_answer:
                        raise self._error()
                    self._seen_answer, self._role = True, "answer"
            elif char in "{[":
                self._depth += 1
                if self._depth == 1:
                    self._expect_key = char == "{"
                elif self._depth == 2:
                    self._expect_value = False
            elif char in "}]":
                self._depth -= 1
                if self._depth < 0:
                    raise self._error()
            elif self._depth == 1 and char == ":":
                self._expect_value = True
            elif self._depth == 1 and char == ",":
                self._expect_key, self._expect_value, self._key = True, False, None
        decoded = self._decode_prefix(self._answer_raw)
        if len(decoded) > 16000 or not decoded.startswith(self._decoded):
            raise self._error()
        delta, self._decoded = decoded[len(self._decoded) :], decoded
        return delta

    def _decode_prefix(self, raw):
        result = []
        offset = 0
        escapes = {
            '"': '"',
            "\\": "\\",
            "/": "/",
            "b": "\b",
            "f": "\f",
            "n": "\n",
            "r": "\r",
            "t": "\t",
        }
        while offset < len(raw):
            char = raw[offset]
            if char != "\\":
                result.append(char)
                offset += 1
                continue
            if offset + 1 >= len(raw):
                break
            escaped = raw[offset + 1]
            if escaped in escapes:
                result.append(escapes[escaped])
                offset += 2
                continue
            if escaped != "u":
                raise self._error()
            if offset + 6 > len(raw):
                break
            try:
                value = int(raw[offset + 2 : offset + 6], 16)
            except ValueError as exc:
                raise self._error() from exc
            offset += 6
            if 0xD800 <= value <= 0xDBFF:
                if offset + 6 > len(raw):
                    break
                if raw[offset : offset + 2] != "\\u":
                    raise self._error()
                try:
                    low = int(raw[offset + 2 : offset + 6], 16)
                except ValueError as exc:
                    raise self._error() from exc
                if not 0xDC00 <= low <= 0xDFFF:
                    raise self._error()
                result.append(chr(0x10000 + ((value - 0xD800) << 10) + low - 0xDC00))
                offset += 6
            elif 0xDC00 <= value <= 0xDFFF:
                raise self._error()
            else:
                result.append(chr(value))
        return "".join(result)
