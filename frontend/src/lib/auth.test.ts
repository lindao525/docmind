import test from 'node:test';
import assert from 'node:assert/strict';
import { createAuthSession, oidcSettings } from './auth.ts';
import type { AuthManager } from './auth.ts';

function harness(expires = 2000) {
  let user = { access_token: 'access-secret', expires_at: expires, id_token: 'id-secret', profile: { name: '测试用户' } } as Awaited<ReturnType<AuthManager['getUser']>>;
  let renewals = 0; let removals = 0;
  const manager: AuthManager = {
    getUser: async () => user, removeUser: async () => { removals++; user = null; },
    signinRedirect: async () => {}, signinRedirectCallback: async () => { if (!user) throw Error(); return user; },
    signinSilent: async () => { renewals++; await new Promise(resolve => setTimeout(resolve, 5)); user = { access_token: 'rotated-access', expires_at: 3000, profile: { name: '测试用户' } }; return user; },
    signoutRedirect: async () => {}, clearStaleState: async () => {},
  };
  return { manager, session: createAuthSession({ manager, now: () => 1000 }), renewals: () => renewals, removals: () => removals };
}
test('OIDC正式配置启用授权码PKCE；UserStore内存、sessionStorage仅短时state', async () => {
  const persisted = new Map<string, string>();
  const storage: Storage = { get length() { return persisted.size; }, clear() { persisted.clear(); }, getItem: key => persisted.get(key) ?? null, key: index => [...persisted.keys()][index] ?? null, removeItem: key => { persisted.delete(key); }, setItem: (key, value) => { persisted.set(key, value); } };
  const settings = oidcSettings('http://127.0.0.1:5173', storage);
  assert.equal(settings.response_type, 'code'); assert.equal(settings.disablePKCE, false); assert.equal(settings.automaticSilentRenew, false); assert.equal(settings.staleStateAgeInSeconds, 300);
  assert.equal(settings.authority, 'http://127.0.0.1:18080/realms/docmind'); assert.equal(settings.client_id, 'docmind-browser');
  await settings.userStore!.set('token-bearing-user', 'access-secret refresh-secret'); assert.equal(persisted.size, 0);
  await settings.stateStore!.set('transaction', 'pkce-state'); assert.equal(persisted.get('docmind.oidc.state.transaction'), 'pkce-state');
});
test('有效会话仅在内存发布显示名；临近到期并发请求只刷新一次', async () => {
  const h = harness(1050); const values = await Promise.all(Array.from({ length: 12 }, () => h.session.getToken()));
  assert.deepEqual(new Set(values), new Set(['rotated-access'])); assert.equal(h.renewals(), 1);
  assert.deepEqual(h.session.getSnapshot(), { authenticated: true, displayName: '测试用户' });
  assert.equal(JSON.stringify(h.session.getSnapshot()).includes('secret'), false);
});
test('刷新失败清会话，不返回旧token，不自动重试', async () => {
  const h = harness(1001); h.manager.signinSilent = async () => { throw new Error('provider secret'); };
  await assert.rejects(h.session.getToken(), /会话刷新失败/); assert.equal(h.session.getSnapshot().authenticated, false); assert.ok(h.removals() >= 1);
  await assert.rejects(h.session.getToken(), /登录会话已失效/);
});
test('主动清会话发生在刷新期间时，迟到刷新不可复活登录', async () => {
  const h = harness(1001); const attempt = h.session.getToken(); await new Promise(resolve => setTimeout(resolve, 1)); await h.session.clear();
  await assert.rejects(attempt); assert.equal(h.session.getSnapshot().authenticated, false); await assert.rejects(h.session.getToken());
});
test('StrictMode重复登录回调只消费一次；退出立即清空本机会话', async () => {
  const h = harness(); let callbacks = 0; const complete = h.manager.signinRedirectCallback;
  let staleCleared = false;
  h.manager.clearStaleState = async () => { staleCleared = true; };
  h.manager.signinRedirectCallback = async () => { assert.equal(staleCleared, true); callbacks++; return complete(); };
  await Promise.all([h.session.completeLogin(), h.session.completeLogin()]); assert.equal(callbacks, 1); assert.equal(h.session.getSnapshot().authenticated, true);
  await h.session.logout(); assert.equal(h.session.getSnapshot().authenticated, false);
});
test('临近到期事件和前台请求共享刷新；空闲access过期仍可刷新，失败清会话', async () => {
  const h = harness(1010); let expiring!: () => void; let expired!: () => void;
  h.manager.events = { addAccessTokenExpiring: fn => { expiring = fn; }, addAccessTokenExpired: fn => { expired = fn; }, addSilentRenewError: () => {} };
  const session = createAuthSession({ manager: h.manager, now: () => 1000 });
  expiring(); expired(); assert.equal(await session.getToken(), 'rotated-access'); assert.equal(h.renewals(), 1);
  const failed = harness(999); let onExpired!: () => void;
  failed.manager.events = { addAccessTokenExpiring: () => {}, addAccessTokenExpired: fn => { onExpired = fn; }, addSilentRenewError: () => {} };
  failed.manager.signinSilent = async () => { throw Error('refresh expired'); };
  const failedSession = createAuthSession({ manager: failed.manager, now: () => 1000 }); onExpired();
  await new Promise(resolve => setTimeout(resolve, 0)); assert.equal(failedSession.getSnapshot().authenticated, false); assert.ok(failed.removals() >= 1);
});
