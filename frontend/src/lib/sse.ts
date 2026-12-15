import type { AnswerRequest, AnswerResponse } from './contracts.ts';
import type { ApiClient } from './api.ts';

export class StreamError extends Error { constructor(message = '事件流协议无效；本次草稿和暂存回答已作废，未自动重试。') { super(message); this.name = 'StreamError'; } }
export interface Frame { event: string; identifier: string; data: string }
export interface ProgressEvent { schema_version: '1'; request_id: string; sequence: number; stage: string; [key: string]: string | number }
export interface StreamCallbacks { signal?: AbortSignal; onAccepted?: (requestId: string) => void; onProgress?: (event: ProgressEvent) => void; onDraft?: (text: string, unverified: true) => void; onDiscard?: () => void }
const fail = (): never => { throw new StreamError(); };
const namePattern = /^[A-Za-z0-9_]{1,80}$/;
const uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const byteLength = (value: string) => new TextEncoder().encode(value).length;

/** Standard SSE framing; no implicit id, replacement UTF-8, reconnection or replay. */
export class SSEDecoder {
  private decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
  private total = 0; private lineSize = 0; private frameSize = 0; private frames = 0;
  private line = ''; private fields = new Map<string, string>(); private data: string[] = [];
  private pendingCR = false; private first = true;
  feed(part: Uint8Array): Frame[] {
    this.total += part.byteLength; if (this.total > 16 * 1024 * 1024) fail();
    let text: string; try { text = this.decoder.decode(part, { stream: true }); } catch { return fail(); }
    const output: Frame[] = [];
    for (const char of text) {
      if (this.first) { this.first = false; if (char === '\ufeff') continue; }
      if (this.pendingCR) { this.pendingCR = false; if (char === '\n') continue; }
      if (char === '\r' || char === '\n') {
        const frame = this.finishLine(); this.pendingCR = char === '\r'; if (frame) output.push(frame);
      } else { this.line += char; this.lineSize += byteLength(char); if (this.lineSize > 1024 * 1024) fail(); }
    }
    return output;
  }
  private finishLine(): Frame | null {
    const line = this.line; this.line = ''; this.frameSize += this.lineSize + 1; this.lineSize = 0;
    if (this.frameSize > 2 * 1024 * 1024) fail();
    if (!line) {
      if (++this.frames > 16384) fail();
      let result: Frame | null = null;
      if (this.data.length) {
        if (this.fields.size !== 2 || !this.fields.has('event') || !this.fields.has('id')) fail();
        result = { event: this.fields.get('event')!, identifier: this.fields.get('id')!, data: this.data.join('\n') };
      } else if (this.fields.size) fail();
      this.fields.clear(); this.data = []; this.frameSize = 0; return result;
    }
    if (line.startsWith(':')) return null;
    const at = line.indexOf(':'); const field = at < 0 ? line : line.slice(0, at);
    let value = at < 0 ? '' : line.slice(at + 1); if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event' || field === 'id') { if (this.fields.has(field) || !value || value.includes('\0')) fail(); this.fields.set(field, value); }
    else if (field === 'data') this.data.push(value);
    return null;
  }
  finish(): void {
    try { this.decoder.decode(); } catch { fail(); }
    if (this.line || this.fields.size || this.data.length || this.frameSize) fail();
  }
}

/** JSON.parse alone silently accepts repeated keys; stream envelopes must not. */
export function uniqueJson(raw: string): unknown {
  let pos = 0; let depth = 0;
  const ws = () => { while (/[\x20\t\r\n]/.test(raw[pos] ?? '') && pos < raw.length) pos++; };
  function string(): string {
    const start = pos++; let escape = false;
    while (pos < raw.length) { const ch = raw[pos++]; if (!escape && ch === '"') { try { return JSON.parse(raw.slice(start, pos)) as string; } catch { return fail(); } } if (!escape && ch === '\\') escape = true; else escape = false; }
    return fail();
  }
  function value(): unknown {
    ws(); if (++depth > 64) fail(); let output: unknown;
    if (raw[pos] === '{') {
      pos++; const object: Record<string, unknown> = Object.create(null); ws();
      if (raw[pos] !== '}') {
        for (;;) { ws(); if (raw[pos] !== '"') fail(); const key = string(); ws(); if (raw[pos++] !== ':' || Object.hasOwn(object, key)) fail(); object[key] = value(); ws(); if (raw[pos] !== ',') break; pos++; }
      }
      if (raw[pos++] !== '}') fail(); output = object;
    } else if (raw[pos] === '[') {
      pos++; const array: unknown[] = []; ws(); if (raw[pos] !== ']') { for (;;) { array.push(value()); ws(); if (raw[pos] !== ',') break; pos++; } }
      if (raw[pos++] !== ']') fail(); output = array;
    } else if (raw[pos] === '"') output = string();
    else {
      const token = /^(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)/.exec(raw.slice(pos))?.[0];
      if (!token) return fail(); pos += token.length;
      try { output = JSON.parse(token); } catch { return fail(); }
      if (typeof output === 'number' && !Number.isFinite(output)) fail();
    }
    depth--; return output;
  }
  const result = value(); ws(); if (pos !== raw.length) fail(); return result;
}

type JsonObject = Record<string, unknown>;
const obj = (x: unknown): x is JsonObject => Boolean(x && typeof x === 'object' && !Array.isArray(x));
type Check = (x: unknown) => boolean;
const str: Check = x => typeof x === 'string';
const integer: Check = x => typeof x === 'number' && Number.isSafeInteger(x);
const nonnegative: Check = x => integer(x) && (x as number) >= 0;
const number: Check = x => typeof x === 'number' && Number.isFinite(x);
const uuid: Check = x => str(x) && uuidPattern.test(x as string);
const nullable = (check: Check): Check => x => x === null || check(x);
const array = (check: Check): Check => x => Array.isArray(x) && x.every(check);
const literal = (...allowed: unknown[]): Check => x => allowed.includes(x);
const shape = (fields: Record<string, Check>): Check => x => obj(x) && Object.entries(fields).every(([key, check]) => check(x[key]));
const index = shape({ document_id: uuid, chunk_set_id: uuid, index_id: uuid });
const receipt = shape({ model: str, profile_sha256: str, prompt_version: str, prompt_sha256: str, input_bytes: nonnegative, max_input_bytes: nonnegative, max_output_tokens: nonnegative, model_requests: nonnegative, input_tokens: nonnegative, output_tokens: nonnegative, provider_request_id: nullable(str), model_call_id: nullable(uuid), finish_reason: str });
const rerank = shape({ model: str, profile_sha256: str, input_sha256: str, input_bytes: nonnegative, candidate_count: nonnegative, document_count: nonnegative, model_requests: nonnegative, input_tokens: nonnegative, provider_request_id: str, model_call_id: uuid });
const parsingWarning = shape({ code: str, message: str });
const chunkCitation = shape({ section_index: integer, role: literal('body', 'table_header'), start_char: nonnegative, end_char: integer, chunk_start_char: nonnegative, chunk_end_char: integer });
const source: Check = x => index(x) && shape({ filename: str, chunk_id: uuid, ordinal: integer, citations: array(chunkCitation), parsing_warnings: array(parsingWarning), chunk_warnings: array(parsingWarning) })(x);
const location = shape({ document_id: str, chunk_set_id: str, index_id: str, chunk_id: str, filename: str, section_index: integer, start_char: nonnegative, end_char: integer, text: str, page_number: nullable(integer), heading: nullable(str), role: str, source_url: str, original_url: str, readback_url: str, warning_codes: array(str) });
const anchor = shape({ evidence_id: nullable(str), text: str, text_sha256: str, chunk_text_sha256: str, chunk_start_char: nonnegative, chunk_end_char: integer, locations: array(location) });
const provenance = shape({ origin_request_id: uuid, generation: receipt, verification: receipt, query_rewrite: nullable(receipt), reranking: nullable(rerank), retrieval_model_requests: nonnegative, retrieval_model_input_tokens: nonnegative });
const cache = shape({ state: literal('hit', 'miss', 'bypass'), reason: str, new_model_requests: nullable(nonnegative), created_at: nullable(str), age_seconds: nullable(nonnegativeNumber), origin_digest: nullable(str), provenance: nullable(provenance) });
function nonnegativeNumber(x: unknown) { return number(x) && (x as number) >= 0; }
const retrieval = shape({ request_id: uuid, question: str, profile_sha256: str, model_input_tokens: nonnegative, model_requests: nonnegative, sources: array(index), policy: obj, status: literal('evidence', 'no_candidates', 'below_threshold', 'context_budget_exhausted'), evidence: array(shape({ evidence_id: str, score: number, text: str, text_sha256: str, sources: array(source), score_details: obj })), context: str, context_chars: nonnegative, context_format: literal('json-evidence-v1'), budget_unit: literal('unicode_codepoints'), stats: shape({ raw_candidates: nonnegative, threshold_excluded: nonnegative, exact_duplicates: nonnegative, overlap_excluded: nonnegative, budget_excluded: nonnegative, top_k_excluded: nonnegative, selected: nonnegative }), score_kind: literal('cosine', 'bm25', 'rrf', 'rerank', 'query_rrf'), reranking: nullable(rerank), query_rewrite: nullable(receipt) });
export function validateAnswer(value: unknown, requestId: string): AnswerResponse {
  if (!shape({ request_id: uuid, status: literal('answered', 'insufficient_evidence'), answer: str, citations: array(shape({ evidence_id: str, text_sha256: str, sources: array(source) })), retrieval, generation: nullable(receipt), reason: nullable(str), claims: array(shape({ claim_id: str, text: str, anchors: array(anchor) })), support_check: obj, verification: nullable(receipt), cache: nullable(cache) })(value)) fail();
  const answer = value as AnswerResponse;
  if (answer.request_id.toLowerCase() !== requestId || answer.retrieval.request_id.toLowerCase() !== requestId) fail();
  if (answer.cache?.state === 'hit') {
    const origin = answer.cache.provenance;
    if (answer.status !== 'answered' || !answer.claims.length || !answer.citations.length || answer.generation !== null || answer.verification !== null || answer.retrieval.query_rewrite !== null || answer.retrieval.reranking !== null || answer.retrieval.model_requests !== 0 || answer.retrieval.model_input_tokens !== 0 || answer.cache.new_model_requests !== 0 || !origin || origin.origin_request_id.toLowerCase() === requestId || !origin.generation.model_call_id || !origin.verification.model_call_id) fail();
  }
  return answer;
}

export class AnswerStream {
  requestId: string | null = null; sequence = 0; draftEnabled = false; draft = ''; terminal: 'final' | 'error' | null = null; done = false;
  private result: AnswerResponse | null = null;
  private errorCode: string | null = null;
  consume(frame: Frame): JsonObject {
    const value = uniqueJson(frame.data); if (!obj(value) || this.done) return fail();
    const common = ['schema_version', 'request_id', 'sequence'];
    const fields: Record<string, string[]> = { accepted: ['draft_enabled'], draft_delta: ['text', 'unverified'], final: ['result'], error: ['code', 'message', 'discard_draft', 'original_status', 'retry_requires_new_request'], done: ['outcome'] };
    const event = frame.event;
    if (event !== 'progress' && (!Object.hasOwn(fields, event) || [...common, ...fields[event]].sort().join() !== Object.keys(value).sort().join())) return fail();
    if (!uuid(value.request_id)) return fail(); const requestId = (value.request_id as string).toLowerCase();
    if (value.schema_version !== '1' || !integer(value.sequence) || value.sequence !== this.sequence + 1 || frame.identifier !== String(value.sequence) || (this.requestId !== null && requestId !== this.requestId) || (this.sequence === 0 && event !== 'accepted') || (this.sequence > 0 && event === 'accepted') || (this.terminal !== null && event !== 'done')) return fail();
    if (event === 'accepted') { if (typeof value.draft_enabled !== 'boolean') return fail(); this.draftEnabled = value.draft_enabled; }
    else if (event === 'progress') {
      if (!str(value.stage) || !namePattern.test(value.stage as string) || !common.every(k => Object.hasOwn(value, k)) || Object.entries(value).some(([k, v]) => ![...common, 'stage'].includes(k) && (!namePattern.test(k) || !nonnegative(v)))) return fail();
    } else if (event === 'draft_delta') {
      if (!this.draftEnabled || value.unverified !== true || !str(value.text) || Array.from(value.text as string).length > 16000) return fail();
      this.draft += value.text; if (Array.from(this.draft).length > 16000) return fail();
    } else if (event === 'final') { this.result = validateAnswer(value.result, requestId); this.terminal = 'final'; }
    else if (event === 'error') {
      if (!str(value.code) || !namePattern.test(value.code as string) || !str(value.message) || Array.from(value.message as string).length > 1000 || value.discard_draft !== true || !integer(value.original_status) || (value.original_status as number) < 400 || (value.original_status as number) > 599 || value.retry_requires_new_request !== true) return fail();
      this.terminal = 'error'; this.result = null; this.draft = ''; this.errorCode = value.code as string;
    } else if (event === 'done') { if (!this.terminal || value.outcome !== this.terminal) return fail(); this.done = true; }
    this.requestId = requestId; this.sequence = value.sequence as number; return value;
  }
  discard(): void { this.draft = ''; this.result = null; }
  finish(): AnswerResponse {
    if (!this.done || this.terminal !== 'final' || !this.result) { const code = this.errorCode; this.discard(); throw new StreamError(code ? `回答失败（${code}）；草稿已作废，重试须提交新请求。` : undefined); }
    this.draft = ''; return this.result;
  }
}

export async function streamAnswer(api: Pick<ApiClient, 'fetch'>, request: AnswerRequest, callbacks: StreamCallbacks = {}): Promise<AnswerResponse> {
  const state = new AnswerStream(); const decoder = new SSEDecoder(); let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
  const aborted = () => { if (callbacks.signal?.aborted) throw new DOMException('请求已取消，草稿和暂存回答已作废。', 'AbortError'); };
  const cancel = () => { void reader?.cancel().catch(() => undefined); };
  try {
    aborted();
    const response = await api.fetch('/api/v1/answers/stream', { method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' }, body: JSON.stringify(request), signal: callbacks.signal });
    const body = response.body;
    if (response.status !== 200 || response.headers.get('content-type')?.split(';')[0].trim() !== 'text/event-stream' || !body) throw new StreamError();
    reader = body.getReader(); callbacks.signal?.addEventListener('abort', cancel, { once: true }); aborted();
    for (;;) {
      const part = await reader.read(); aborted(); if (part.done) break;
      for (const frame of decoder.feed(part.value)) {
        const value = state.consume(frame);
        if (frame.event === 'accepted') callbacks.onAccepted?.(state.requestId!);
        else if (frame.event === 'progress') callbacks.onProgress?.(value as ProgressEvent);
        else if (frame.event === 'draft_delta') callbacks.onDraft?.(state.draft, true);
        else if (frame.event === 'error') callbacks.onDiscard?.();
      }
    }
    decoder.finish(); const result = state.finish(); aborted(); callbacks.onDiscard?.(); return result;
  } catch (error) {
    state.discard(); callbacks.onDiscard?.(); await reader?.cancel().catch(() => undefined);
    if (callbacks.signal?.aborted) throw new DOMException('请求已取消，草稿和暂存回答已作废。', 'AbortError');
    if (error instanceof StreamError) throw error;
    throw new StreamError('回答连接未完成；草稿和暂存回答已作废，未自动重试。');
  } finally { callbacks.signal?.removeEventListener('abort', cancel); reader?.releaseLock(); }
}
