import test from 'node:test';
import assert from 'node:assert/strict';
import { AnswerStream, SSEDecoder, StreamError, streamAnswer, uniqueJson, validateAnswer } from './sse.ts';
import type { AnswerResponse } from './contracts.ts';
const id = '627f9290-a8cb-42b1-9a33-e57f74b2973f';
const encoder = new TextEncoder();
function result(): AnswerResponse {
  return {
    request_id: id, status: 'insufficient_evidence', answer: '证据不足，无法给出结论。', citations: [], generation: null, reason: 'no_evidence', claims: [], support_check: {}, verification: null, cache: null,
    retrieval: { request_id: id, question: '问题', profile_sha256: 'a'.repeat(64), model_input_tokens: 0, model_requests: 0, sources: [], policy: {}, status: 'no_candidates', evidence: [], context: '', context_chars: 0, context_format: 'json-evidence-v1', budget_unit: 'unicode_codepoints', stats: { raw_candidates: 0, threshold_excluded: 0, exact_duplicates: 0, overlap_excluded: 0, budget_excluded: 0, top_k_excluded: 0, selected: 0 }, score_kind: 'cosine', reranking: null, query_rewrite: null },
  };
}
function event(name: string, sequence: number, fields: Record<string, unknown>, requestId = id, newline = '\n'): string {
  return `event: ${name}${newline}id: ${sequence}${newline}data: ${JSON.stringify({ schema_version: '1', request_id: requestId, sequence, ...fields })}${newline}${newline}`;
}
const accepted = () => event('accepted', 1, { draft_enabled: true });
const draft = () => event('draft_delta', 2, { text: '草稿😀', unverified: true });
const final = (sequence = 3) => event('final', sequence, { result: result() });
const done = (sequence = 4) => event('done', sequence, { outcome: 'final' });
function apiFor(bytes: Uint8Array[], count = { value: 0 }) {
  return { async fetch() { count.value++; return new Response(new ReadableStream<Uint8Array>({ start(controller) { for (const part of bytes) controller.enqueue(part); controller.close(); } }), { headers: { 'Content-Type': 'text/event-stream; charset=utf-8' } }); } };
}
const body = { question: '问题', series_ids: [id] };
test('按单字节分帧UTF8、BOM、CRLF、心跳、多行data，完整保留中文和emoji', async () => {
  const stream = '\ufeff: heartbeat\r\n\r\n' + [accepted(), draft(), final(), done()].join('').replaceAll('\n', '\r\n');
  const chunks = [...encoder.encode(stream)].map(byte => new Uint8Array([byte])); const drafts: string[] = []; let discarded = 0;
  const answer = await streamAnswer(apiFor(chunks), body, { onDraft: (text, unverified) => { assert.equal(unverified, true); drafts.push(text); }, onDiscard: () => { discarded++; } });
  assert.equal(answer.status, 'insufficient_evidence'); assert.equal(answer.answer, '证据不足，无法给出结论。'); assert.deepEqual(drafts, ['草稿😀']); assert.equal(discarded, 1);
  const decoder = new SSEDecoder(); assert.deepEqual(decoder.feed(encoder.encode('event: accepted\nid: 1\ndata: {\ndata: "x": 1}\n\n')), [{ event: 'accepted', identifier: '1', data: '{\n"x": 1}' }]); decoder.finish();
});
test('final仅暂存，缺少done时EOF使草稿与最终回答均作废且无重试', async () => {
  const count = { value: 0 }; let visible = ''; let discards = 0;
  await assert.rejects(streamAnswer(apiFor([encoder.encode(accepted() + draft() + final())], count), body, { onDraft: text => { visible = text; }, onDiscard: () => { visible = ''; discards++; } }), StreamError);
  assert.equal(visible, ''); assert.equal(discards, 1); assert.equal(count.value, 1);
});
test('done终态到达前不交付final，拒答也是合法已验证final终态', async () => {
  let controller!: ReadableStreamDefaultController<Uint8Array>; let committed = false;
  const api = { async fetch() { return new Response(new ReadableStream<Uint8Array>({ start(c) { controller = c; } }), { headers: { 'Content-Type': 'text/event-stream' } }); } };
  const pending = streamAnswer(api, body).then(answer => { committed = true; return answer; });
  await new Promise(resolve => setTimeout(resolve, 0)); controller.enqueue(encoder.encode(accepted() + draft() + final()));
  await new Promise(resolve => setTimeout(resolve, 0)); assert.equal(committed, false);
  controller.enqueue(encoder.encode(done())); controller.close(); assert.equal((await pending).status, 'insufficient_evidence'); assert.equal(committed, true);
});
test('重复序号、乱序、跨request、版本、未声明草稿和重复字段全部失败关闭', async () => {
  const corruptions = [
    accepted() + event('draft_delta', 1, { text: 'x', unverified: true }),
    accepted() + event('progress', 3, { stage: 'retrieving' }),
    accepted() + event('progress', 2, { stage: 'retrieving' }, '11111111-1111-1111-1111-111111111111'),
    accepted().replace('"schema_version":"1"', '"schema_version":"2"'),
    accepted().replace('draft_enabled":true', 'draft_enabled":false') + draft(),
    accepted().replace('"sequence":1', '"sequence":1,"sequence":1'),
    event('progress', 1, { stage: 'retrieving' }),
    accepted() + event('draft_delta', 2, { text: 'x', unverified: false }),
    accepted() + event('progress', 2, { stage: 'invalid-stage', rows: 1 }),
    accepted() + event('progress', 2, { stage: 'retrieving', rows: -1 }),
    accepted() + final(2) + event('done', 3, { outcome: 'error' }),
    accepted() + final(2) + event('progress', 3, { stage: 'retrieving' }),
    accepted() + final(2) + done(3) + done(4),
    accepted().replace('id: 1', 'id: 01'),
  ];
  for (const stream of corruptions) { let discarded = false; await assert.rejects(streamAnswer(apiFor([encoder.encode(stream)]), body, { onDiscard: () => { discarded = true; } })); assert.equal(discarded, true); }
});
test('服务器error必须discard_draft、new request和done(error)，永不采用草稿', async () => {
  const failure = event('error', 3, { code: 'model_unavailable', message: 'temporary', discard_draft: true, original_status: 503, retry_requires_new_request: true });
  let visible = '';
  await assert.rejects(streamAnswer(apiFor([encoder.encode(accepted() + draft() + failure + event('done', 4, { outcome: 'error' }))]), body, { onDraft: text => { visible = text; }, onDiscard: () => { visible = ''; } }), /model_unavailable/);
  assert.equal(visible, '');
  await assert.rejects(streamAnswer(apiFor([encoder.encode(accepted() + draft() + failure.replace('discard_draft":true', 'discard_draft":false'))]), body));
});
test('截断UTF8、未完成帧、非法UTF8和缺event/id不得提交', async () => {
  for (const chunks of [[encoder.encode(accepted()), new Uint8Array([0xf0, 0x9f])], [encoder.encode(accepted() + 'event: final\nid: 2')], [new Uint8Array([0xff])], [encoder.encode('data: {}\n\n')]]) await assert.rejects(streamAnswer(apiFor(chunks), body));
  assert.throws(() => uniqueJson('{"a":1,"a":2}')); assert.throws(() => uniqueJson('{"a":{"x":1,"x":2}}')); assert.throws(() => uniqueJson('[1,]')); assert.throws(() => uniqueJson('1e999')); assert.throws(() => uniqueJson('{"a":NaN}'));
});
test('取消会关闭reader并清草稿，延迟final不复活；预取消不发请求', async () => {
  const abort = new AbortController(); let cancelled = 0; let visible = ''; let controller!: ReadableStreamDefaultController<Uint8Array>;
  const api = { async fetch() { return new Response(new ReadableStream<Uint8Array>({ start(c) { controller = c; }, cancel() { cancelled++; } }), { headers: { 'Content-Type': 'text/event-stream' } }); } };
  const pending = streamAnswer(api, body, { signal: abort.signal, onDraft: text => { visible = text; }, onDiscard: () => { visible = ''; } });
  await new Promise(resolve => setTimeout(resolve, 0)); controller.enqueue(encoder.encode(accepted() + draft())); await new Promise(resolve => setTimeout(resolve, 0)); assert.equal(visible, '草稿😀'); abort.abort();
  await assert.rejects(pending, { name: 'AbortError' }); assert.equal(cancelled, 1); assert.equal(visible, '');
  const count = { value: 0 }; await assert.rejects(streamAnswer(apiFor([], count), body, { signal: abort.signal }), { name: 'AbortError' }); assert.equal(count.value, 0);
});
test('最终回执完整校验requestId、检索结构与缓存本次/历史用量分离', () => {
  assert.equal(validateAnswer(result(), id).status, 'insufficient_evidence');
  const cross = result(); cross.retrieval.request_id = '11111111-1111-1111-1111-111111111111'; assert.throws(() => validateAnswer(cross, id));
  const malformed = result(); malformed.retrieval.model_requests = -1; assert.throws(() => validateAnswer(malformed, id));
  const hit = result(); hit.cache = { state: 'hit', reason: 'exact', new_model_requests: 0, created_at: null, age_seconds: 1, origin_digest: null, provenance: null }; assert.throws(() => validateAnswer(hit, id));
  const historicalId = '11111111-1111-1111-1111-111111111111';
  const receipt = { model: 'receipt-fixture', profile_sha256: 'a'.repeat(64), prompt_version: 'v1', prompt_sha256: 'b'.repeat(64), input_bytes: 20, max_input_bytes: 1000, max_output_tokens: 100, model_requests: 1, input_tokens: 5, output_tokens: 5, provider_request_id: 'historical-provider-request', model_call_id: historicalId, finish_reason: 'stop' };
  hit.status = 'answered'; hit.claims = [{ claim_id: 'C1', text: '已有依据的历史结论', anchors: [] }]; hit.citations = [{ evidence_id: 'E1', text_sha256: 'a'.repeat(64), sources: [] }];
  hit.cache.provenance = { origin_request_id: historicalId, generation: receipt, verification: receipt, query_rewrite: null, reranking: null, retrieval_model_requests: 1, retrieval_model_input_tokens: 100 };
  assert.equal(validateAnswer(hit, id).cache?.provenance?.generation.input_tokens, 5);
  hit.generation = receipt; assert.throws(() => validateAnswer(hit, id)); hit.generation = null;
  hit.retrieval.model_requests = 1; assert.throws(() => validateAnswer(hit, id));
});
test('响应状态及Content-Type不符合SSE时不读取、不重连', async () => {
  for (const response of [new Response('{}', { headers: { 'Content-Type': 'application/json' } }), new Response('', { status: 202, headers: { 'Content-Type': 'text/event-stream' } })]) {
    let requests = 0; await assert.rejects(streamAnswer({ fetch: async () => { requests++; return response; } }, body)); assert.equal(requests, 1);
  }
});
test('状态机完成后拒绝额外事件，finish缺done会清暂存结果', () => {
  const state = new AnswerStream(); const decoder = new SSEDecoder();
  for (const frame of decoder.feed(encoder.encode(accepted() + final(2)))) state.consume(frame);
  assert.throws(() => state.finish()); assert.equal(state.draft, '');
});
