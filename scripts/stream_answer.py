"""Lesson 21's local POST/SSE client; run with ``python -m scripts.stream_answer``.

No token arguments, automatic reconnect, provider protocol, or persistent content
logs. The verified answer is committed to the display only after matching done.
"""

import argparse
import codecs
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx2
from dotenv import dotenv_values
from pydantic import ValidationError

from app.generation.models import AnswerRequest, AnswerResponse
from scripts.keycloak_demo import KeycloakDemoError, authorization_code_login

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NAME = re.compile(r"[A-Za-z0-9_]{1,80}\Z", re.ASCII)


class ClientError(RuntimeError):
    """Only implementation-owned diagnostics; never echo HTTP bodies or secrets."""


def safe_text(value: str) -> str:
    """Neutralize terminal escapes, bidi overrides, C1 and other format controls."""
    return "".join(
        char if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"} else "\ufffd"
        for char in value
    )


def local_url(value: str, *, origin_only=False) -> str:
    try:
        url = urlsplit(value)
        url.port
        valid = (
            url.scheme in {"http", "https"}
            and url.hostname in {"127.0.0.1", "::1"}
            and url.username is None
            and url.password is None
            and not url.query
            and not url.fragment
            and not any(char.isspace() for char in value)
            and (not origin_only or url.path in {"", "/"})
        )
    except ValueError:
        valid = False
    if not valid:
        raise ClientError("地址必须是 127.0.0.1 或 ::1 的本机地址，且不能包含凭据或查询参数。")
    return value.rstrip("/")


def unique_json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate JSON field")
            value[key] = item
        return value

    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda _: invalid())
    except (ValueError, UnicodeError, TypeError):
        raise ClientError("JSON 格式无效，或存在重复字段。") from None


def invalid():
    raise ValueError("non-finite JSON number")


@dataclass(frozen=True)
class Frame:
    event: str
    identifier: str
    data: str


class SSEDecoder:
    """Independent standard SSE framing with strict incremental UTF-8 and bounds."""

    def __init__(
        self,
        *,
        max_bytes=16 * 1024 * 1024,
        max_line=1024 * 1024,
        max_frame=2 * 1024 * 1024,
        max_frames=16384,
    ):
        self.limits = max_bytes, max_line, max_frame, max_frames
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self.total = self.line_size = self.frame_size = self.frames = 0
        self.line = []
        self.fields = {}
        self.data = []
        self.pending_cr = False
        self.first = True

    def feed(self, part: bytes):
        self.total += len(part)
        if self.total > self.limits[0]:
            raise ClientError("事件流超过客户端大小上限。")
        try:
            text = self.decoder.decode(part)
        except UnicodeError:
            raise ClientError("事件流包含无效 UTF-8。") from None
        for char in text:
            if self.first:
                self.first = False
                if char == "\ufeff":
                    continue
            if self.pending_cr:
                self.pending_cr = False
                if char == "\n":
                    continue
            if char in "\r\n":
                frame = self._line()
                self.pending_cr = char == "\r"
                if frame is not None:
                    yield frame
            else:
                self.line.append(char)
                self.line_size += len(char.encode("utf-8"))
                if self.line_size > self.limits[1]:
                    raise ClientError("事件行超过客户端大小上限。")

    def _line(self):
        line, self.line = "".join(self.line), []
        self.frame_size += self.line_size + 1
        self.line_size = 0
        if self.frame_size > self.limits[2]:
            raise ClientError("事件帧超过客户端大小上限。")
        if not line:
            self.frames += 1
            if self.frames > self.limits[3]:
                raise ClientError("事件帧数量超过客户端上限。")
            frame = None
            if self.data:
                if set(self.fields) != {"event", "id"}:
                    raise ClientError("事件缺少显式 event 或 id。")
                frame = Frame(self.fields["event"], self.fields["id"], "\n".join(self.data))
            elif self.fields:
                raise ClientError("事件缺少 data。")
            self.fields, self.data, self.frame_size = {}, [], 0
            return frame
        if line.startswith(":"):
            return None  # Heartbeats are not application events and have no sequence.
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field in {"event", "id"}:
            if field in self.fields or not value or "\0" in value:
                raise ClientError("事件字段重复或无效。")
            self.fields[field] = value
        elif field == "data":
            self.data.append(value)
        # retry/extension fields do not grant reconnection or replay permission.
        return None

    def finish(self):
        try:
            self.decoder.decode(b"", final=True)
        except UnicodeError:
            raise ClientError("事件流在 UTF-8 字符中间中断。") from None
        if self.line or self.fields or self.data or self.frame_size:
            raise ClientError("事件流在完整帧结束前中断。")


class AnswerStream:
    """Fail closed on duplicate, reordered, cross-request or incomplete events."""

    def __init__(self):
        self.request_id = None
        self.sequence = 0
        self.draft_enabled = False
        self.terminal = None
        self.done = False
        self.result = None
        self.draft_chars = 0
        self.error = None

    def consume(self, frame: Frame):
        value = unique_json(frame.data)
        if not isinstance(value, dict) or self.done:
            raise ClientError("事件结构或结束顺序无效。")
        common = {"schema_version", "request_id", "sequence"}
        name = frame.event
        fields = {
            "accepted": {"draft_enabled"},
            "draft_delta": {"text", "unverified"},
            "final": {"result"},
            "error": {
                "code",
                "message",
                "discard_draft",
                "original_status",
                "retry_requires_new_request",
            },
            "done": {"outcome"},
        }
        if name != "progress" and (name not in fields or set(value) != common | fields[name]):
            raise ClientError("事件名称或字段不符合版本 1 契约。")
        try:
            request_id = str(UUID(value["request_id"]))
        except (KeyError, ValueError, TypeError, AttributeError):
            raise ClientError("事件 request_id 无效。") from None
        sequence = value.get("sequence")
        if (
            value.get("schema_version") != "1"
            or type(sequence) is not int
            or sequence != self.sequence + 1
            or frame.identifier != str(sequence)
            or (self.request_id is not None and request_id != self.request_id)
            or (self.sequence == 0 and name != "accepted")
            or (self.sequence > 0 and name == "accepted")
            or (self.terminal is not None and name != "done")
        ):
            raise ClientError("事件版本、请求标识、序号或顺序无效。")
        if name == "accepted":
            if type(value["draft_enabled"]) is not bool:
                raise ClientError("accepted 草稿策略无效。")
            self.draft_enabled = value["draft_enabled"]
        elif name == "progress":
            if not common | {"stage"} <= set(value) or not isinstance(value["stage"], str):
                raise ClientError("progress 事件无效。")
            if not NAME.fullmatch(value["stage"]) or any(
                not NAME.fullmatch(key) or type(item) is not int or item < 0
                for key, item in value.items()
                if key not in common | {"stage"}
            ):
                raise ClientError("progress 事件只允许阶段名称和非负计数。")
        elif name == "draft_delta":
            if (
                not self.draft_enabled
                or value["unverified"] is not True
                or not isinstance(value["text"], str)
                or len(value["text"]) > 16000
            ):
                raise ClientError("草稿事件与已声明策略不一致。")
            self.draft_chars += len(value["text"])
            if self.draft_chars > 16000:
                raise ClientError("累计草稿超过回答长度上限。")
        elif name == "final":
            try:
                result = AnswerResponse.model_validate_json(
                    json.dumps(value["result"]), strict=True
                )
            except (ValidationError, ValueError, TypeError):
                raise ClientError("最终回答结构无效。") from None
            if (
                str(result.request_id) != request_id
                or str(result.retrieval.request_id) != request_id
            ):
                raise ClientError("最终回答的请求标识不一致。")
            if result.cache is not None and result.cache.state == "hit":
                origin = result.cache.provenance
                if (
                    result.status != "answered"
                    or not result.claims
                    or not result.citations
                    or result.generation is not None
                    or result.verification is not None
                    or result.retrieval.query_rewrite is not None
                    or result.retrieval.reranking is not None
                    or result.retrieval.model_requests != 0
                    or result.retrieval.model_input_tokens != 0
                    or result.cache.new_model_requests != 0
                    or origin is None
                    or str(origin.origin_request_id) == request_id
                    or origin.generation.model_call_id is None
                    or origin.verification.model_call_id is None
                ):
                    raise ClientError("缓存命中的本次用量与历史回执不一致。")
            self.result, self.terminal = result, "final"
        elif name == "error":
            if (
                not isinstance(value["code"], str)
                or not NAME.fullmatch(value["code"])
                or not isinstance(value["message"], str)
                or len(value["message"]) > 1000
                or value["discard_draft"] is not True
                or type(value["original_status"]) is not int
                or not 400 <= value["original_status"] <= 599
                or value["retry_requires_new_request"] is not True
            ):
                raise ClientError("失败事件结构无效。")
            self.terminal, self.result = "error", None
            self.error = value
        elif name == "done":
            if self.terminal is None or value["outcome"] != self.terminal:
                raise ClientError("done 结果与终止事件不一致。")
            self.done = True
        self.request_id, self.sequence = request_id, sequence
        return value

    def finish(self):
        if not self.done:
            self.result = None
            raise ClientError("连接在 done 前结束；本次草稿和暂存回答均已作废。")


def load_request(path: Path | None, demo_series: bool) -> AnswerRequest:
    try:
        if demo_series:
            report = unique_json((DATA / "lesson20/http-verification.json").read_bytes())
            body = {
                "question": "星桥资料的发布批准窗口为周几？",
                "series_ids": [str(UUID(report["jobs"]["r1"]["series_id"]))],
                "retrieval_mode": "hybrid",
                "candidate_k": 5,
                "top_k": 5,
            }
        else:
            body = unique_json(path.read_bytes())
        return AnswerRequest.model_validate_json(json.dumps(body))
    except (OSError, KeyError, TypeError, ValueError, ValidationError):
        raise ClientError("请求文件或第二十课本机样本记录无效；未发送任何回答请求。") from None


def login(role: str) -> str:
    values = dotenv_values(ROOT / ".env", interpolate=False)
    password = values.get("DOCMIND_DEMO_" + role.upper() + "_PASSWORD")
    issuer = values.get("DOCMIND_OIDC_ISSUER")
    if not password or not issuer:
        raise ClientError(
            "本机 .env 缺少已有演示账号密码或 OIDC issuer；请先恢复第十七课认证配置。"
        )
    local_url(issuer)
    tokens = authorization_code_login(
        "dm-" + role,
        password,
        issuer=issuer,
        client_id=values.get("DOCMIND_OIDC_CLIENT_ID") or "docmind-browser",
    )
    return tokens["access_token"]


def open_events(path: Path | None):
    if path is None:
        return None
    resolved, allowed = path.resolve(), DATA.resolve()
    if allowed.drive.lower() != "d:" or not resolved.is_relative_to(allowed):
        raise ClientError("事件元数据文件必须位于项目 D 盘 data 目录内。")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if not resolved.resolve().is_relative_to(allowed):
        raise ClientError("事件元数据文件不能通过链接离开 data 目录。")
    return resolved.open("x", encoding="utf-8")


def run_stream(client, base, token, body, *, output, errors, events=None):
    decoder, state = SSEDecoder(), AnswerStream()
    try:
        with client.stream(
            "POST",
            base + "/api/v1/answers/stream",
            json=body.model_dump(mode="json"),
            headers={"Authorization": "Bearer " + token, "Accept": "text/event-stream"},
            follow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise ClientError(f"请求未进入事件流（HTTP {response.status_code}）；未自动重试。")
            if (
                response.headers.get("content-type", "").split(";")[0].strip()
                != "text/event-stream"
            ):
                raise ClientError("服务器未返回 text/event-stream。")
            for chunk in response.iter_bytes():
                for frame in decoder.feed(chunk):
                    value = state.consume(frame)
                    if events is not None:
                        # Deliberately omit question, draft, result, citations and error messages.
                        record = {
                            key: value[key] for key in ("schema_version", "request_id", "sequence")
                        }
                        record["event"] = frame.event
                        if frame.event == "error":
                            record["code"] = value["code"]
                            record["original_status"] = value["original_status"]
                        if frame.event == "done":
                            record["outcome"] = value["outcome"]
                        events.write(json.dumps(record) + "\n")
                        events.flush()
                    if frame.event == "accepted":
                        print(f"[已受理] request_id={state.request_id}", file=errors, flush=True)
                    elif frame.event == "progress":
                        print("[进度] " + value["stage"], file=errors, flush=True)
                    elif frame.event == "draft_delta":
                        print(
                            "[未验证草稿，不可作为结论] " + safe_text(value["text"]),
                            file=output,
                            flush=True,
                        )
            decoder.finish()
            state.finish()
        if state.terminal == "error":
            print(
                f"[回答失败] code={state.error['code']}；"
                f"original_status={state.error['original_status']}；"
                "本次草稿已作废，服务器未提交最终回答；重试须提交新请求。",
                file=errors,
            )
            return 1
        print("[最终回答；此前草稿已被替换]", file=output)
        print(safe_text(state.result.answer), file=output)
        print(f"[状态] {state.result.status}；引用数：{len(state.result.citations)}", file=output)
        if state.result.cache is not None:
            print(
                f"[缓存] {state.result.cache.state}；"
                f"本次模型请求数：{state.result.cache.new_model_requests}",
                file=output,
            )
        return 0
    except KeyboardInterrupt:
        print("[已取消] 连接已关闭；本次草稿和暂存回答均已作废。", file=errors)
        return 130
    except (ClientError, httpx2.HTTPError):
        print("[本次内容已作废] 草稿及暂存回答均不可作为结论。", file=errors)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="本机 PKCE 登录后，以 POST 增量读取回答 SSE；不自动重连。"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--request", type=Path, help="AnswerRequest JSON 文件（sources 或 series_ids 二选一）"
    )
    source.add_argument(
        "--demo-series",
        action="store_true",
        help="使用第二十课已有虚构星桥样本；hybrid 查询会调用向量模型，回答可能调用付费模型",
    )
    parser.add_argument(
        "--role",
        choices=("reader", "admin"),
        default="reader",
        help="已有本机演示账号，默认 reader",
    )
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:18000", help="仅允许本机字面回环地址"
    )
    parser.add_argument(
        "--events-output", type=Path, help="可选：新建 D 盘项目 data 内事件元数据 JSONL；不记录内容"
    )
    args = parser.parse_args(argv)
    events = None
    try:
        base = local_url(args.base_url, origin_only=True)
        body = load_request(args.request, args.demo_series)
        events = open_events(args.events_output)
        token = login(args.role)
        with httpx2.Client(
            timeout=httpx2.Timeout(600, connect=10), trust_env=False, follow_redirects=False
        ) as client:
            return run_stream(
                client, base, token, body, output=sys.stdout, errors=sys.stderr, events=events
            )
    except KeyboardInterrupt:
        print("[已取消] 未提交最终回答。", file=sys.stderr)
        return 130
    except ClientError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (KeycloakDemoError, httpx2.HTTPError, OSError):
        # Do not stringify arbitrary network/OS exceptions: URLs and headers may contain secrets.
        print(
            "客户端未完成；请检查本机认证配置、请求文件、服务状态或事件契约。未自动重试。",
            file=sys.stderr,
        )
        return 1
    finally:
        if events is not None:
            events.close()


if __name__ == "__main__":
    raise SystemExit(main())
