import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiClient, ApiError, expectedDocumentUrl, newIdempotencyKey, safeApiUrl } from './api.ts';
import { unicodeSlice } from './contracts.ts';

const origin = 'http://127.0.0.1:5173';
const id = '80f3d2f3-b55e-415d-b23c-bb433a29ae67';
const source = `/api/v1/documents/${id}/chunk-sets/${id}/source`;
test('默认fetch保留浏览器globalThis接收者', async () => {
  const originalFetch = globalThis.fetch;
  let calls = 0;
  try {
    globalThis.fetch = async function (this: typeof globalThis, url, init) {
      assert.equal(this, globalThis);
      assert.equal(String(url), `${origin}/api/v1/access/session`);
      assert.equal(new Headers(init?.headers).get('Authorization'), 'Bearer test-token');
      calls++;
      return Response.json({ authenticated: true });
    };
    const api = new ApiClient({ origin, getToken: async () => 'test-token', getScope: () => ({}) });
    assert.deepEqual(await api.session(), { authenticated: true });
    assert.equal(calls, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
test('组织级知识库列表和创建不继承已选知识库且范围头不可伪造', async () => {
  const calls: { url: string; init: RequestInit }[] = [];
  const api = new ApiClient({ origin, getToken: async () => 'test-token', getScope: () => ({ organizationId: 'org-nondefault', knowledgeBaseId: 'kb-already-selected' }), fetch: async (url, init) => { calls.push({ url: String(url), init: init! }); return Response.json({}); } });
  const forgedHeaders = { Authorization: 'Bearer forged', 'X-Docmind-Organization-Id': 'org-forged', 'X-Docmind-Knowledge-Base-Id': 'kb-forged' };
  await api.knowledgeBases();
  await api.knowledgeBases('next page');
  await api.createKnowledgeBase({ name: '新知识库', description: '组织级创建' });
  await api.request('/api/v1/knowledge-bases', { headers: forgedHeaders }, 'organization');
  await api.request('/api/v1/access/session', { headers: forgedHeaders }, false);
  await api.session();
  await api.request('/api/v1/document-series', { headers: forgedHeaders });
  assert.equal(calls.length, 7);
  assert.equal(calls[0].url, `${origin}/api/v1/knowledge-bases`);
  assert.equal(calls[1].url, `${origin}/api/v1/knowledge-bases?before=next%20page`);
  assert.equal(calls[2].url, `${origin}/api/v1/knowledge-bases`);
  assert.equal(calls[2].init.method, 'POST');
  assert.equal(new Headers(calls[2].init.headers).get('Content-Type'), 'application/json');
  assert.deepEqual(JSON.parse(String(calls[2].init.body)), { name: '新知识库', description: '组织级创建' });
  for (const { init } of calls) assert.equal(new Headers(init.headers).get('Authorization'), 'Bearer test-token');
  for (const { init } of calls.slice(0, 4)) {
    const headers = new Headers(init.headers);
    assert.equal(headers.get('X-Docmind-Organization-Id'), 'org-nondefault');
    assert.equal(headers.has('X-Docmind-Knowledge-Base-Id'), false);
  }
  for (const { init } of calls.slice(4, 6)) {
    const headers = new Headers(init.headers);
    assert.equal(headers.has('X-Docmind-Organization-Id'), false);
    assert.equal(headers.has('X-Docmind-Knowledge-Base-Id'), false);
  }
  const scopedHeaders = new Headers(calls[6].init.headers);
  assert.equal(scopedHeaders.get('X-Docmind-Organization-Id'), 'org-nondefault');
  assert.equal(scopedHeaders.get('X-Docmind-Knowledge-Base-Id'), 'kb-already-selected');
});

test('拒绝跨站、userinfo、URL路径混淆；验证发生在读取令牌之前', async () => {
  let reads = 0; let calls = 0;
  const api = new ApiClient({ origin, getToken: async () => { reads++; return 'secret'; }, getScope: () => ({}), fetch: async () => { calls++; return Response.json({}); } });
  for (const path of ['https://attacker.test/api/v1/documents/a', '//attacker.test/api/v1/x', 'http://attacker@127.0.0.1:5173/api/v1/x', '/api/v1/../x', '/api/v1/%2e%2e/x', '/api/v1/x#fragment', '/api/v1\\documents/x', ' /api/v1/x']) await assert.rejects(api.request(path));
  assert.equal(reads, 0); assert.equal(calls, 0);
  assert.equal(safeApiUrl('/api/v1/access/session', origin), `${origin}/api/v1/access/session`);
});
test('引用只接受准确documents来源路径，原件和回读各自校验', () => {
  assert.equal(expectedDocumentUrl(source, origin, 'source'), origin + source);
  assert.throws(() => expectedDocumentUrl('/api/v1/access/session', origin, 'source'));
  assert.throws(() => expectedDocumentUrl(source + '?token=secret', origin, 'source'));
  assert.throws(() => expectedDocumentUrl(source, origin, 'original'));
  const readback = `/api/v1/documents/${id}/chunk-sets/${id}/indexes/${id}/citations/${id}?start_char=1&end_char=3&text_sha256=${'a'.repeat(64)}`;
  assert.equal(expectedDocumentUrl(readback, origin, 'readback'), origin + readback);
  assert.throws(() => expectedDocumentUrl(readback + '&start_char=2', origin, 'readback'));
  assert.throws(() => expectedDocumentUrl(readback.replace('end_char=3', 'end_char=1'), origin, 'readback'));
  assert.throws(() => expectedDocumentUrl(readback.replace('end_char=3', 'end_char=9007199254740993'), origin, 'readback'));
});
test('受保护请求使用真实scope、禁止跳转、禁缓存，不重试401', async () => {
  const calls: { url: string; init: RequestInit }[] = []; let cleared = 0;
  const api = new ApiClient({ origin, getToken: async () => 'token', getScope: () => ({ organizationId: 'org-selected', knowledgeBaseId: 'kb-selected' }), onUnauthorized: () => { cleared++; }, fetch: async (url, init) => { calls.push({ url: String(url), init: init! }); return new Response('{}', { status: 401 }); } });
  await assert.rejects(api.jobs(), ApiError);
  assert.equal(calls.length, 1); assert.equal(cleared, 1);
  const { init } = calls[0]; const headers = new Headers(init.headers);
  assert.equal(headers.get('authorization'), 'Bearer token'); assert.equal(headers.get('X-Docmind-Organization-Id'), 'org-selected'); assert.equal(headers.get('X-Docmind-Knowledge-Base-Id'), 'kb-selected');
  assert.equal(init.redirect, 'error'); assert.equal(init.credentials, 'omit'); assert.equal(init.cache, 'no-store');
});
test('会话引导不继承组织和知识库选择；上传使用quoted随机幂等键及单file表单', async () => {
  const calls: RequestInit[] = [];
  const api = new ApiClient({ origin, getToken: async () => 'token', getScope: () => ({ organizationId: 'org', knowledgeBaseId: 'kb' }), fetch: async (_url, init) => { calls.push(init!); return Response.json({}); } });
  await api.session(); assert.equal(new Headers(calls[0].headers).has('X-Docmind-Organization-Id'), false);
  await api.upload(new File(['hello'], '报告.txt'), id);
  await api.upload(new File(['hello'], '报告.txt'), id);
  const key = new Headers(calls[1].headers).get('Idempotency-Key')!;
  assert.match(key, /^"[A-Za-z0-9][A-Za-z0-9._:-]{7,127}"$/); assert.notEqual(key, new Headers(calls[2].headers).get('Idempotency-Key'));
  assert.equal(new Headers(calls[1].headers).has('Content-Type'), false);
  assert.deepEqual([...(calls[1].body as FormData).keys()], ['file']); assert.notEqual(newIdempotencyKey(), newIdempotencyKey());
});
test('历史引用保留不可变版本路径并通过鉴权fetch下载；Unicode按码点切片', async () => {
  let called = ''; let authorization = '';
  const api = new ApiClient({ origin, getToken: async () => 'token', getScope: () => ({}), fetch: async (url, init) => { called = String(url); authorization = new Headers(init!.headers).get('Authorization')!; return Response.json({ document_id: id, text: '甲😀乙', sections: [], warnings: [] }); } });
  const snapshot = await api.source(source); assert.equal(called, origin + source); assert.equal(snapshot.text, '甲😀乙'); assert.equal(authorization, 'Bearer token');
  assert.equal(unicodeSlice('甲😀乙', 1, 2), '😀');
});
