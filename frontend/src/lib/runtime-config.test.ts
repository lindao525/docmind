import test from 'node:test';
import assert from 'node:assert/strict';
import { createRuntimeConfigLoader, parseRuntimeConfig } from './runtime-config.ts';
import { createAuthSession, oidcSettings } from './auth.ts';
import type { AuthManager } from './auth.ts';

const origin = 'http://127.0.0.1:5173';
const development = { environment: 'development', public_origin: origin, oidc_authority: 'http://127.0.0.1:18080/realms/docmind', oidc_client_id: 'docmind-browser' };
const asText = (patch: Record<string, unknown> = {}) => JSON.stringify({ ...development, ...patch });
const jsonResponse = (text = asText(), headers: HeadersInit = {}) => new Response(text, { headers: { 'content-type': 'application/json', ...headers } });
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}

test('公开配置仅接受四字段并冻结；开发与统一入口lab均可显式加载', () => {
  const config = parseRuntimeConfig(asText(), origin);
  assert.deepEqual(config, development);
  assert.equal(Object.isFrozen(config), true);
  assert.throws(() => { (config as { oidc_client_id: string }).oidc_client_id = 'mutated'; }, TypeError);
  const labOrigin = 'http://127.0.0.1:28000';
  assert.equal(parseRuntimeConfig(asText({ environment: 'lab', public_origin: labOrigin, oidc_authority: `${labOrigin}/realms/docmind` }), labOrigin).environment, 'lab');
});

test('拒绝错误origin、未知字段、secret字段、缺字段与非法client id', () => {
  for (const patch of [
    { public_origin: 'http://127.0.0.1:5174' }, { secret: 'must-not-be-public' },
    { modelKey: 'must-not-be-public' }, { environment: 'preview' }, { oidc_client_id: 'client\nsecret' },
  ]) assert.throws(() => parseRuntimeConfig(asText(patch), origin), /公开配置加载失败/);
  assert.throws(() => parseRuntimeConfig(JSON.stringify({ public_origin: origin }), origin));
  assert.throws(() => parseRuntimeConfig(JSON.stringify([development]), origin));
});

test('production强制origin和issuer均为HTTPS；外部HTTP即使lab也被拒绝', () => {
  const production = { environment: 'production', public_origin: 'https://docs.example.test', oidc_authority: 'https://identity.example.test/realms/docmind' };
  assert.equal(parseRuntimeConfig(asText(production), production.public_origin).environment, 'production');
  assert.throws(() => parseRuntimeConfig(asText({ ...production, oidc_authority: development.oidc_authority }), production.public_origin));
  assert.throws(() => parseRuntimeConfig(asText({ environment: 'production' }), origin));
  assert.throws(() => parseRuntimeConfig(asText({ environment: 'lab', oidc_authority: 'http://identity.example.test/realms/docmind' }), origin));
  assert.throws(() => parseRuntimeConfig(asText({ environment: 'development', public_origin: 'http://docs.example.test' }), 'http://docs.example.test'));
});

test('HTTP本地模式仅接受literal loopback，拒绝localhost与IPv4别名', () => {
  const ipv6Origin = 'http://[::1]:5173';
  assert.equal(parseRuntimeConfig(asText({ public_origin: ipv6Origin, oidc_authority: 'http://[::1]:18080/realms/docmind' }), ipv6Origin).public_origin, ipv6Origin);
  for (const authority of ['http://localhost:18080/realms/docmind', 'http://127.1:18080/realms/docmind', 'http://2130706433:18080/realms/docmind', 'http://127.0.0.2:18080/realms/docmind']) {
    assert.throws(() => parseRuntimeConfig(asText({ oidc_authority: authority }), origin));
  }
});

test('拒绝URL凭据、query、fragment、反斜线和原始或编码路径穿越', () => {
  for (const authority of [
    'http://user:password@127.0.0.1:18080/realms/docmind',
    'http://127.0.0.1:18080/realms/docmind#fragment', 'http://127.0.0.1:18080/realms/docmind?query=value',
    'http://127.0.0.1:18080/a/../realms/docmind', 'http://127.0.0.1:18080/a/./realms/docmind',
    'http://127.0.0.1:18080/a/%2e%2e/realms/docmind', 'http://127.0.0.1:18080/a\\realms/docmind',
  ]) assert.throws(() => parseRuntimeConfig(asText({ oidc_authority: authority }), origin));
  assert.throws(() => parseRuntimeConfig(asText({ public_origin: `${origin}/` }), origin));
});

test('非法JSON、类型和超限UTF8输入仅产生固定中文错误', () => {
  for (const text of ['{secret payload', 'null', asText({ oidc_authority: 42 }), `${asText()}${' '.repeat(4096)}`, `${asText()}${'汉'.repeat(1400)}`]) {
    assert.throws(() => parseRuntimeConfig(text, origin), error => {
      assert.equal((error as Error).message, '工作台公开配置加载失败，请检查部署配置后手动重试。');
      assert.equal((error as Error).message.includes('secret payload'), false);
      return true;
    });
  }
});

test('加载仅请求same-origin固定路径且禁缓存和重定向；加载前不可读', async () => {
  let calls = 0;
  const loader = createRuntimeConfigLoader(async (url, options) => {
    calls++;
    assert.equal(url, `${origin}/workspace-config.json`);
    assert.equal(options.cache, 'no-store'); assert.equal(options.credentials, 'same-origin'); assert.equal(options.redirect, 'error');
    assert.ok(options.signal instanceof AbortSignal);
    return jsonResponse();
  }, () => origin);
  assert.throws(() => loader.get());
  assert.deepEqual(await loader.load(), development);
  assert.equal(calls, 1); assert.equal(loader.get().oidc_authority, development.oidc_authority);
});

test('响应状态、类型、声明长度与分块实际长度均受约束', async () => {
  const encoder = new TextEncoder();
  const oversizedStream = new ReadableStream<Uint8Array>({ start(controller) { controller.enqueue(encoder.encode(' '.repeat(4097))); controller.close(); } });
  for (const response of [
    new Response('upstream secret', { status: 503 }), new Response(asText(), { headers: { 'content-type': 'text/html' } }),
    jsonResponse(asText(), { 'content-length': '4097' }),
    new Response(oversizedStream, { headers: { 'content-type': 'application/json' } }),
    jsonResponse('{invalid secret json'),
  ]) {
    const loader = createRuntimeConfigLoader(async () => response, () => origin);
    await assert.rejects(loader.load(), /公开配置加载失败/);
    assert.throws(() => loader.get());
  }
});

test('迟到成功不能覆盖较新配置；迟到失败不能清除较新成功', async () => {
  for (const staleResponse of [jsonResponse(), jsonResponse('{bad')]) {
    const first = deferred<Response>(); let calls = 0;
    const loader = createRuntimeConfigLoader(async () => ++calls === 1 ? first.promise : jsonResponse(asText({ oidc_client_id: 'new-client' })), () => origin);
    const stale = loader.load();
    const rejected = assert.rejects(stale, /公开配置加载失败/);
    await loader.load();
    first.resolve(staleResponse);
    await rejected;
    assert.equal(loader.get().oidc_client_id, 'new-client');
  }
});

test('失败立即清空旧配置、不自动重试；仅显式重试可恢复', async () => {
  let calls = 0;
  const loader = createRuntimeConfigLoader(async () => {
    calls++;
    if (calls === 2) throw Error('private upstream details');
    return jsonResponse();
  }, () => origin);
  await loader.load();
  const failure = loader.load();
  assert.throws(() => loader.get());
  await assert.rejects(failure, /公开配置加载失败/);
  assert.equal(calls, 2); assert.throws(() => loader.get());
  await loader.load(); assert.equal(calls, 3); assert.deepEqual(loader.get(), development);
});

test('超时终止请求且迟到响应不能恢复配置；手动重试重新取配置', async () => {
  const first = deferred<Response>(); let signal: AbortSignal | null | undefined; let calls = 0;
  const loader = createRuntimeConfigLoader(async (_, options) => {
    calls++;
    if (calls === 1) { signal = options.signal; return first.promise; }
    return jsonResponse();
  }, () => origin, 15);
  await assert.rejects(loader.load(), /公开配置加载失败/);
  assert.equal(signal?.aborted, true); assert.equal(calls, 1);
  first.resolve(jsonResponse());
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.throws(() => loader.get());
  await loader.load(); assert.equal(calls, 2); assert.deepEqual(loader.get(), development);
});

test('OIDC生产会话无公开配置拒绝启动；旧helper仅限精确开发origin且支持部署identity', () => {
  const storage: Storage = { length: 0, clear() {}, getItem: () => null, key: () => null, removeItem() {}, setItem() {} };
  assert.throws(() => createAuthSession({ origin: 'https://docs.example.test', sessionStorage: storage }), /公开配置加载失败/);
  assert.throws(() => oidcSettings('https://docs.example.test', storage), /公开配置加载失败/);
  assert.throws(() => oidcSettings('http://127.0.0.1:28000', storage), /公开配置加载失败/);
  assert.equal(oidcSettings(origin, storage).authority, development.oidc_authority);
  const deploymentOrigin = 'https://docs.example.test';
  const identity = parseRuntimeConfig(asText({ environment: 'production', public_origin: deploymentOrigin, oidc_authority: 'https://identity.example.test/realms/team', oidc_client_id: 'deployed-browser' }), deploymentOrigin);
  const settings = oidcSettings(deploymentOrigin, storage, identity);
  assert.equal(settings.authority, identity.oidc_authority); assert.equal(settings.client_id, identity.oidc_client_id);
  assert.equal(settings.redirect_uri, `${deploymentOrigin}/auth/callback`);
  const manager: AuthManager = {
    getUser: async () => null, removeUser: async () => {}, signinRedirect: async () => {},
    signinRedirectCallback: async () => { throw Error('unused'); }, signinSilent: async () => null,
    signoutRedirect: async () => {}, clearStaleState: async () => {},
  };
  assert.equal(createAuthSession({ manager }).getSnapshot().authenticated, false);
});
