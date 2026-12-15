import type { DocumentContent, DocumentSeriesInfo, IngestionJobInfo, JobEventInfo, KnowledgeBaseCapabilities, KnowledgeBaseInfo, LifecycleInfo, MaintenanceInfo, MaintenanceKind, Page, QuoteAnchor, RevisionPage, Scope, SessionInfo } from './contracts.ts';

export class ApiError extends Error {
  status: number; code: string;
  constructor(status: number, code = 'request_failed') { super(`请求未完成（HTTP ${status}，${code}）；未自动重试。`); this.status = status; this.code = code; }
}
export interface ApiOptions { getToken: () => Promise<string>; getScope: () => Scope; origin?: string; fetch?: typeof fetch; onUnauthorized?: () => void | Promise<void> }
const uuid = '[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}';
const sourcePath = new RegExp(`^/api/v1/documents/${uuid}/chunk-sets/${uuid}/source$`);
const originalPath = new RegExp(`^/api/v1/documents/${uuid}/original$`);
const readbackPath = new RegExp(`^/api/v1/documents/${uuid}/chunk-sets/${uuid}/indexes/${uuid}/citations/${uuid}$`);
export function expectedDocumentUrl(value: string, origin: string, kind: 'source' | 'original' | 'readback'): string {
  const url = safeApiUrl(value, origin);
  const parsed = new URL(url);
  if (!(kind === 'source' ? sourcePath : kind === 'original' ? originalPath : readbackPath).test(parsed.pathname)) throw new Error('引用地址不属于允许的文档路径。');
  if (kind !== 'readback' && parsed.search) throw new Error('来源地址不能包含查询参数。');
  if (kind === 'readback') {
    const p = parsed.searchParams;
    if ([...p.keys()].length !== 3 || !/^\d+$/.test(p.get('start_char') ?? '') || !/^[1-9]\d*$/.test(p.get('end_char') ?? '') || !Number.isSafeInteger(Number(p.get('start_char'))) || !Number.isSafeInteger(Number(p.get('end_char'))) || !/^[a-f0-9]{64}$/.test(p.get('text_sha256') ?? '') || Number(p.get('start_char')) >= Number(p.get('end_char'))) throw new Error('引用回读参数无效。');
  }
  return url;
}
export function safeApiUrl(value: string, origin: string): string {
  if (/[\s\\\u0000-\u001f\u007f]/.test(value) || /%(?:2f|5c|2e)/i.test(value)) throw new Error('API 地址无效。');
  const url = new URL(value, origin);
  if (url.origin !== new URL(origin).origin || url.username || url.password || url.hash || !url.pathname.startsWith('/api/v1/') || value.startsWith('//') || /(?:^|\/)\.\.?(?:\/|$)/.test(value.split('?')[0])) throw new Error('只允许当前站点的 API 地址。');
  return url.href;
}
export function newIdempotencyKey(): string { return `"${crypto.randomUUID()}"`; }
export class ApiClient {
  origin: string;
  private options: ApiOptions;
  private transport: typeof fetch;
  constructor(options: ApiOptions) { this.options = options; this.origin = options.origin ?? window.location.origin; this.transport = options.fetch ?? globalThis.fetch.bind(globalThis); }
  async fetch(path: string, init: RequestInit = {}, includeScope: boolean | 'organization' = true): Promise<Response> {
    // Validate before reading a credential, including URLs returned inside untrusted content.
    const url = safeApiUrl(path, this.origin);
    const scope = { ...this.options.getScope() };
    const headers = new Headers(init.headers);
    headers.set('Authorization', `Bearer ${await this.options.getToken()}`);
    headers.delete('X-Docmind-Organization-Id'); headers.delete('X-Docmind-Knowledge-Base-Id');
    if (includeScope && scope.organizationId) headers.set('X-Docmind-Organization-Id', scope.organizationId);
    if (includeScope === true && scope.knowledgeBaseId) headers.set('X-Docmind-Knowledge-Base-Id', scope.knowledgeBaseId);
    const response = await this.transport(url, { ...init, headers, redirect: 'error', credentials: 'omit', cache: 'no-store' });
    if (!response.ok) {
      if (response.status === 401) await this.options.onUnauthorized?.();
      let code = 'request_failed';
      try { const body = await response.json(); if (typeof body?.error?.code === 'string' && /^[A-Za-z0-9_]{1,80}$/.test(body.error.code)) code = body.error.code; } catch { /* Never expose arbitrary server bodies. */ }
      throw new ApiError(response.status, code);
    }
    return response;
  }
  async request<T>(path: string, init: RequestInit = {}, includeScope: boolean | 'organization' = true): Promise<T> { return (await this.fetch(path, init, includeScope)).json() as Promise<T>; }
  session() { return this.request<SessionInfo>('/api/v1/access/session', {}, false); }
  knowledgeBases(before?: string | null) { return this.request<Page<KnowledgeBaseInfo>>(`/api/v1/knowledge-bases${cursor(before)}`, {}, 'organization'); }
  createKnowledgeBase(value: { name: string; description?: string }) { return this.request<KnowledgeBaseInfo>('/api/v1/knowledge-bases', json('POST', value), 'organization'); }
  capabilities(id: string) { return this.request<KnowledgeBaseCapabilities>(`/api/v1/knowledge-bases/${encodeURIComponent(id)}/capabilities`); }
  series(before?: string | null) { return this.request<Page<DocumentSeriesInfo>>(`/api/v1/document-series${cursor(before)}`); }
  revisions(id: string, before?: number | null) { return this.request<RevisionPage>(`/api/v1/document-series/${encodeURIComponent(id)}/revisions${before ? `?before_revision_no=${before}` : ''}`); }
  jobs(before?: string | null) { return this.request<Page<IngestionJobInfo>>(`/api/v1/ingestion-jobs${cursor(before)}`); }
  job(id: string) { return this.request<IngestionJobInfo>(`/api/v1/ingestion-jobs/${encodeURIComponent(id)}`); }
  jobEvents(id: string) { return this.request<JobEventInfo[]>(`/api/v1/ingestion-jobs/${encodeURIComponent(id)}/events`); }
  upload(file: File, knowledgeBaseId: string, signal?: AbortSignal) {
    const form = new FormData(); form.set('file', file);
    return this.request<IngestionJobInfo>(`/api/v1/ingestion-jobs?knowledge_base_id=${encodeURIComponent(knowledgeBaseId)}`, { method: 'POST', body: form, headers: { 'Idempotency-Key': newIdempotencyKey() }, signal });
  }
  uploadRevision(file: File, seriesId: string, baseRevision: number, signal?: AbortSignal) {
    const form = new FormData(); form.set('file', file);
    return this.request<IngestionJobInfo>(`/api/v1/document-series/${encodeURIComponent(seriesId)}/revisions?expected_base_revision=${baseRevision}`, { method: 'POST', body: form, headers: { 'Idempotency-Key': newIdempotencyKey() }, signal });
  }
  lifecycle(id: string) { return this.request<LifecycleInfo>(`/api/v1/document-series/${encodeURIComponent(id)}/lifecycle`); }
  deleteSeries(id: string, generation: number) { return this.request<LifecycleInfo>(`/api/v1/document-series/${encodeURIComponent(id)}/lifecycle`, json('DELETE', { expected_generation: generation })); }
  maintain(id: string, kind: MaintenanceKind, generation: number) { return this.request<MaintenanceInfo>(`/api/v1/document-series/${encodeURIComponent(id)}/maintenance`, json('POST', { kind, expected_generation: generation })); }
  source(url: string, signal?: AbortSignal) { return this.request<DocumentContent>(expectedDocumentUrl(url, this.origin, 'source'), { signal }); }
  readback(url: string, signal?: AbortSignal) { return this.request<QuoteAnchor>(expectedDocumentUrl(url, this.origin, 'readback'), { signal }); }
  async original(url: string, signal?: AbortSignal) { return (await this.fetch(expectedDocumentUrl(url, this.origin, 'original'), { signal })).blob(); }
}
function cursor(value?: string | null) { return value ? `?before=${encodeURIComponent(value)}` : ''; }
function json(method: string, body: unknown): RequestInit { return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }; }
