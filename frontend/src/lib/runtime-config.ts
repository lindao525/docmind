/** Public deployment metadata only. Credentials and provider secrets never belong here. */
export interface RuntimeConfig {
  readonly environment: 'development' | 'lab' | 'production';
  readonly public_origin: string;
  readonly oidc_authority: string;
  readonly oidc_client_id: string;
}

const MAX_BYTES = 4096;
const FIELDS = ['environment', 'public_origin', 'oidc_authority', 'oidc_client_id'];
const FAILURE_MESSAGE = '工作台公开配置加载失败，请检查部署配置后手动重试。';
type ConfigFetcher = (input: string, init: RequestInit) => Promise<Response>;

export class RuntimeConfigError extends Error {
  constructor() { super(FAILURE_MESSAGE); this.name = 'RuntimeConfigError'; }
}

function fail(): never { throw new RuntimeConfigError(); }

function checkedUrl(value: string): URL {
  // Reject ambiguous input before URL parsing normalizes dot segments or IPv4 aliases.
  if (!/^https?:\/\//.test(value) || /[\s\\?#%]/.test(value)) fail();
  if (value.split('/').some(segment => segment === '.' || segment === '..')) fail();
  let url: URL;
  try { url = new URL(value); } catch { return fail(); }
  if (url.username || url.password || url.search || url.hash) fail();
  if (url.href !== value && url.href !== `${value}/`) fail();
  return url;
}

function literalLoopback(url: URL): boolean {
  return url.hostname === '127.0.0.1' || url.hostname === '[::1]';
}

export function parseRuntimeConfig(text: string, currentOrigin: string): Readonly<RuntimeConfig> {
  if (new TextEncoder().encode(text).byteLength > MAX_BYTES) fail();
  let value: unknown;
  try { value = JSON.parse(text); } catch { return fail(); }
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail();
  const record = value as Record<string, unknown>;
  if (Object.keys(record).length !== FIELDS.length || FIELDS.some(field => !Object.hasOwn(record, field))) fail();
  if (FIELDS.some(field => typeof record[field] !== 'string')) fail();
  const config = record as unknown as RuntimeConfig;
  if (!['development', 'lab', 'production'].includes(config.environment)) fail();
  if (!/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(config.oidc_client_id)) fail();
  const origin = checkedUrl(config.public_origin);
  const issuer = checkedUrl(config.oidc_authority);
  if (origin.origin !== config.public_origin || config.public_origin !== currentOrigin) fail();
  for (const url of [origin, issuer]) {
    if (url.protocol !== 'https:' && (config.environment === 'production' || !literalLoopback(url))) fail();
  }
  return Object.freeze({
    environment: config.environment, public_origin: config.public_origin,
    oidc_authority: config.oidc_authority, oidc_client_id: config.oidc_client_id,
  });
}

async function readBoundedJson(response: Response): Promise<string> {
  if (!response.ok || response.redirected || !/^application\/(?:[\w.+-]+\+)?json(?:\s*;|$)/i.test(response.headers.get('content-type') ?? '')) fail();
  const declaredLength = response.headers.get('content-length');
  if (declaredLength !== null && (!/^\d+$/.test(declaredLength) || Number(declaredLength) > MAX_BYTES)) fail();
  if (!response.body) fail();
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let bytes = 0;
  let text = '';
  try {
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      bytes += chunk.value.byteLength;
      if (bytes > MAX_BYTES) fail();
      text += decoder.decode(chunk.value, { stream: true });
    }
    return text + decoder.decode();
  } catch { await reader.cancel().catch(() => undefined); return fail(); }
  finally { reader.releaseLock(); }
}

/** Each explicit attempt invalidates previous state; late responses cannot revive it. */
export function createRuntimeConfigLoader(fetcher: ConfigFetcher, origin: () => string, timeoutMs = 10_000) {
  if (!Number.isFinite(timeoutMs) || timeoutMs < 1 || timeoutMs > 15_000) fail();
  let generation = 0;
  let config: Readonly<RuntimeConfig> | undefined;
  return {
    get(): Readonly<RuntimeConfig> { return config ?? fail(); },
    async load(): Promise<Readonly<RuntimeConfig>> {
      const attempt = ++generation;
      config = undefined;
      const controller = new AbortController();
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        const currentOrigin = origin();
        const url = new URL('/workspace-config.json', currentOrigin).href;
        const timeout = new Promise<never>((_, reject) => {
          timer = setTimeout(() => { controller.abort(); reject(new RuntimeConfigError()); }, timeoutMs);
        });
        const loaded = await Promise.race([
          (async () => {
            const response = await fetcher(url, { cache: 'no-store', credentials: 'same-origin', redirect: 'error', signal: controller.signal });
            return parseRuntimeConfig(await readBoundedJson(response), currentOrigin);
          })(),
          timeout,
        ]);
        if (attempt !== generation) fail();
        config = loaded;
        return loaded;
      } catch { return fail(); }
      finally { if (timer !== undefined) clearTimeout(timer); controller.abort(); }
    },
  };
}

// Browser globals are accessed only during the explicit bootstrap load, never on import.
const runtime = createRuntimeConfigLoader((input, init) => fetch(input, init), () => window.location.origin);
export const loadRuntimeConfig = () => runtime.load();
export const getRuntimeConfig = () => runtime.get();
