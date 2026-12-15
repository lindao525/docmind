import { InMemoryWebStorage, UserManager, WebStorageStateStore } from 'oidc-client-ts';
import type { UserManagerSettings } from 'oidc-client-ts';
import { getRuntimeConfig, RuntimeConfigError } from './runtime-config.ts';
import type { RuntimeConfig } from './runtime-config.ts';

export interface AuthSnapshot { authenticated: boolean; displayName: string | null }
interface SessionUser { access_token: string; expires_at?: number; expired?: boolean; id_token?: string; profile: { name?: unknown; preferred_username?: unknown } }
export interface AuthManager {
  getUser(): Promise<SessionUser | null>;
  removeUser(): Promise<void>;
  signinRedirect(): Promise<void>;
  signinRedirectCallback(): Promise<SessionUser>;
  signinSilent(): Promise<SessionUser | null>;
  signoutRedirect(args?: { id_token_hint?: string }): Promise<void>;
  clearStaleState(): Promise<void>;
  events?: { addAccessTokenExpiring(callback: () => void): void; addAccessTokenExpired(callback: () => void): void; addSilentRenewError(callback: () => void): void };
}
export interface AuthOptions { manager?: AuthManager; origin?: string; sessionStorage?: Storage; now?: () => number }

/** Token-bearing UserStore is memory only. Session storage contains only short-lived PKCE transactions. */
export function oidcSettings(origin: string, storage: Storage, identity?: Readonly<RuntimeConfig>): UserManagerSettings {
  // Keep the existing settings helper usable for the explicit local development fixture.
  // Real sessions always pass validated runtime metadata below, including in development.
  if (!identity && origin !== 'http://127.0.0.1:5173') throw new RuntimeConfigError();
  const authority = identity?.oidc_authority ?? 'http://127.0.0.1:18080/realms/docmind';
  const clientId = identity?.oidc_client_id ?? 'docmind-browser';
  return {
    authority, client_id: clientId,
    redirect_uri: `${origin}/auth/callback`, post_logout_redirect_uri: `${origin}/`,
    response_type: 'code', scope: 'openid profile', disablePKCE: false,
    automaticSilentRenew: false, monitorSession: false, loadUserInfo: false,
    userStore: new WebStorageStateStore({ store: new InMemoryWebStorage() }),
    stateStore: new WebStorageStateStore({ store: storage, prefix: 'docmind.oidc.state.' }),
    staleStateAgeInSeconds: 300, accessTokenExpiringNotificationTimeInSeconds: 60,
  };
}

export function createAuthSession(options: AuthOptions = {}) {
  const now = options.now ?? (() => Date.now() / 1000);
  const manager = options.manager ?? (() => {
    const identity = getRuntimeConfig();
    const origin = options.origin ?? window.location.origin;
    if (origin !== identity.public_origin) throw new RuntimeConfigError();
    return new UserManager(oidcSettings(origin, options.sessionStorage ?? window.sessionStorage, identity));
  })();
  let snapshot: AuthSnapshot = { authenticated: false, displayName: null };
  let refresh: Promise<SessionUser> | null = null;
  let callback: Promise<void> | null = null;
  let epoch = 0;
  const listeners = new Set<() => void>();
  function publish(user: SessionUser | null) {
    const display = user?.profile.name ?? user?.profile.preferred_username;
    const next = { authenticated: Boolean(user), displayName: typeof display === 'string' ? display : null };
    if (next.authenticated === snapshot.authenticated && next.displayName === snapshot.displayName) return;
    snapshot = next;
    for (const listener of listeners) listener();
  }
  async function clear() { epoch += 1; publish(null); await manager.removeUser(); }
  // Use the same refresh single-flight for expiry events and foreground requests.
  // An idle tab's expired access token does not invalidate its usable refresh token.
  manager.events?.addAccessTokenExpiring(() => { void requireUser().catch(() => undefined); });
  manager.events?.addAccessTokenExpired(() => { void requireUser().catch(() => undefined); });
  manager.events?.addSilentRenewError(() => { void clear().catch(() => undefined); });
  async function requireUser(): Promise<SessionUser> {
    const generation = epoch;
    const user = await manager.getUser();
    if (!user || !user.access_token || typeof user.expires_at !== 'number') {
      await clear(); throw new Error('登录会话已失效，请重新登录。');
    }
    if (user.expires_at - now() > 60 && !user.expired) {
      if (generation !== epoch) throw new Error('登录会话已结束。');
      publish(user); return user;
    }
    if (!refresh) {
      refresh = (async () => {
        try {
          const renewed = await manager.signinSilent();
          if (generation !== epoch) { await manager.removeUser(); throw new Error('登录会话已结束。'); }
          if (!renewed?.access_token || renewed.expired || typeof renewed.expires_at !== 'number' || renewed.expires_at <= now()) throw new Error('refresh_failed');
          publish(renewed); return renewed;
        } catch { await clear(); throw new Error('会话刷新失败，请重新登录；请求未自动重试。'); }
        finally { refresh = null; }
      })();
    }
    return refresh;
  }
  return {
    getSnapshot: () => snapshot,
    subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
    async login() {
      try { await manager.clearStaleState(); await manager.signinRedirect(); }
      catch { await clear(); throw new Error('无法启动登录，请检查身份服务。'); }
    },
    completeLogin(): Promise<void> {
      // React development StrictMode may run the callback effect twice.
      callback ??= (async () => {
        const generation = epoch;
        try {
          await manager.clearStaleState();
          const user = await manager.signinRedirectCallback();
          if (generation !== epoch || !user.access_token || user.expired || typeof user.expires_at !== 'number' || user.expires_at <= now()) throw new Error('invalid_callback');
          publish(user); await manager.clearStaleState();
        } catch { await clear(); throw new Error('登录回调无效或已过期，请重新登录。'); }
      })();
      return callback;
    },
    async getToken(): Promise<string> { return (await requireUser()).access_token; },
    async logout() {
      const user = await manager.getUser();
      await clear();
      try { await manager.signoutRedirect({ id_token_hint: user?.id_token }); }
      catch { throw new Error('本机会话已清除，身份服务退出未完成。'); }
    },
    clear,
  };
}
export type AuthSession = ReturnType<typeof createAuthSession>;
