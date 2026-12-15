import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { ApiClient, newIdempotencyKey } from './lib/api.ts';
import { createAuthSession } from './lib/auth.ts';
import { streamAnswer } from './lib/sse.ts';
import type { AnswerResponse, DocumentRevisionInfo, DocumentSeriesInfo, IngestionJobInfo, KnowledgeBaseCapabilities, KnowledgeBaseInfo, QuoteAnchor, QuoteLocation, Scope, SessionInfo } from './lib/contracts.ts';
import { Icon } from './components/Icons.tsx';
import { EvidencePanel } from './components/EvidencePanel.tsx';
import type { EvidenceView } from './components/EvidencePanel.tsx';

const auth = createAuthSession();
const stageLabels: Record<string, string> = { source_upload: '接收原文件', accepted: '等待处理', parsing: '解析原文', persisting: '保存内容', chunking: '划分片段', embedding: '生成向量', vector_indexing: '构建向量索引', keyword_indexing: '构建关键词索引', complete: '处理完成' };
const stateLabels: Record<string, string> = { ready: '已发布', legacy_ready: '尚未完成索引', pending: '处理中', failed: '处理失败', needs_review: '需要人工检查', uploading: '上传中', queued: '排队中', running: '处理中', succeeded: '已完成' };
interface RecoveryDecision { allowed: boolean; blocked_reason: string | null; resume_from: string; requires_source_verification: boolean; can_automatic_retry: boolean; current_attempt: number; remaining_attempts: number; reset_embedding_started: boolean }
interface RecoveryCheck { request: number; loading: boolean; decision?: RecoveryDecision; error?: string }
function recoveryKey(job: IngestionJobInfo) { return `${job.id}:${job.attempt_no}`; }
function recoveryBlockedReason(code: string | null) {
  if (code === 'ingestion_embedding_uncertain') return '模型调用结果不确定，原任务暂不能重试；保留原文件与调用记录。';
  const reasons: Record<string, string> = {
    ingestion_attempts_exhausted: '任务已达到最大执行次数，暂不能重试。',
    budget_exceeded: '当前预算不足以安全恢复，请保留任务与费用记录。',
    document_deleted: '资料已删除，原任务不能重试。',
    document_lifecycle_changed: '资料生命周期已变化，原任务不能重试。',
    ingestion_plan_changed: '当前配置与任务受理时的执行计划不一致，暂不能重试。',
    original_missing: '未找到原文件，暂不能重试。',
    original_integrity_error: '原文件完整性核验未通过，暂不能重试。',
    ingestion_original_unavailable: '原文件暂不可读，可在存储恢复后重新检查。',
    ingestion_source_invalid: '原文件位置或大小核验未通过，暂不能重试。',
    ingestion_artifact_mismatch: '已有处理结果未通过一致性核验，暂不能重试。',
    ingestion_recovery_state_conflict: '任务状态已变化，请刷新任务后重新检查。',
  };
  return reasons[code ?? ''] ?? `恢复条件尚未满足${code ? `（${code}）` : ''}，请保留任务记录并排查后重新检查。`;
}
function errorText(error: unknown) { return error instanceof Error ? error.message : '请求未完成，请检查服务状态后手动重试。'; }
function readableDate(value: string) { const date = new Date(value); return Number.isNaN(date.getTime()) ? '—' : date.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false }); }
function fileSize(value: number) { return value < 1024 * 1024 ? `${Math.max(1, Math.round(value / 1024))} KB` : `${(value / 1024 / 1024).toFixed(1)} MB`; }
function ready(item: DocumentSeriesInfo) { return item.current_ready_revision_no !== null && item.current_ready_document_id !== null; }
function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { const node = ref.current; node?.showModal(); return () => node?.close(); }, []);
  return <dialog ref={ref} className="modal" onCancel={onClose}><header><h2>{title}</h2><button className="icon-button" onClick={onClose} aria-label="关闭对话框"><Icon name="close" /></button></header>{children}</dialog>;
}

export default function App() {
  const identity = useSyncExternalStore(auth.subscribe, auth.getSnapshot);
  const scopeRef = useRef<Scope>({});
  const epoch = useRef(0);
  const sessionEpoch = useRef(0);
  const [api] = useState(() => new ApiClient({ getToken: auth.getToken, getScope: () => scopeRef.current, onUnauthorized: auth.clear }));
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [orgId, setOrgId] = useState('');
  const [kbId, setKbId] = useState('');
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBaseInfo[]>([]);
  const [kbCursor, setKbCursor] = useState<string | null>(null);
  const [capabilities, setCapabilities] = useState<KnowledgeBaseCapabilities | null>(null);
  const [documents, setDocuments] = useState<DocumentSeriesInfo[]>([]);
  const [docCursor, setDocCursor] = useState<string | null>(null);
  const [jobs, setJobs] = useState<IngestionJobInfo[]>([]);
  const [jobCursor, setJobCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [sessionLoading, setSessionLoading] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [tab, setTab] = useState<'documents' | 'answer'>('documents');
  const [filter, setFilter] = useState('');
  const [selected, setSelected] = useState<string[]>([]);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState<AnswerResponse | null>(null);
  const [draft, setDraft] = useState('');
  const [answering, setAnswering] = useState(false);
  const [answerStage, setAnswerStage] = useState('');
  const answerAbort = useRef<AbortController | null>(null);
  const evidenceAbort = useRef<AbortController | null>(null);
  const uploadAbort = useRef<AbortController | null>(null);
  const [evidence, setEvidence] = useState<EvidenceView | null>(null);
  const [evidenceLoading, setEvidenceLoading] = useState(false);
  const [evidenceError, setEvidenceError] = useState('');
  const [evidenceOpen, setEvidenceOpen] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadTarget, setUploadTarget] = useState<DocumentSeriesInfo | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const [history, setHistory] = useState<DocumentSeriesInfo | null>(null);
  const [revisions, setRevisions] = useState<DocumentRevisionInfo[]>([]);
  const [revisionCursor, setRevisionCursor] = useState<number | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const historyEpoch = useRef(0);
  const [createOpen, setCreateOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [newDescription, setNewDescription] = useState('');
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState('');
  const [retrying, setRetrying] = useState('');
  const retryKeys = useRef(new Map<string, string>());
  const [recoveryChecks, setRecoveryChecks] = useState<Record<string, RecoveryCheck>>({});
  const recoveryRequest = useRef(0);
  const org = session?.organizations.find(item => item.id === orgId);
  const kb = knowledgeBases.find(item => item.id === kbId);
  const canWrite = capabilities?.write === true;
  const filtered = documents.filter(item => item.name.toLocaleLowerCase().includes(filter.toLocaleLowerCase()));
  const selectedDocs = documents.filter(item => selected.includes(item.id) && ready(item));
  function publicationStatus(item: DocumentSeriesInfo) {
    const latest = jobs.find(job => job.series_id === item.id && job.revision_no === item.latest_accepted_revision_no);
    const failed = latest?.status === 'failed' || latest?.status === 'needs_review';
    const newerNotice = latest?.status === 'failed' ? '新版处理失败' : latest?.status === 'needs_review' ? '新版需要人工检查' : '新版本尚未发布';
    if (ready(item)) return { label: '可问答', tone: 'ready', newerNotice };
    if (latest && failed) return { label: stateLabels[latest.status], tone: 'warning-tag', newerNotice };
    if (item.current_revision?.state === 'legacy_ready') return { label: stateLabels.legacy_ready, tone: 'pending', newerNotice };
    if (latest && ['uploading', 'queued', 'running'].includes(latest.status)) return { label: stateLabels[latest.status], tone: 'pending', newerNotice };
    return { label: '待发布', tone: 'pending', newerNotice };
  }

  function clearResults() {
    answerAbort.current?.abort(); evidenceAbort.current?.abort();
    answerAbort.current = null; evidenceAbort.current = null;
    setAnswer(null); setDraft(''); setAnswering(false); setAnswerStage('');
    setEvidence(null); setEvidenceError(''); setEvidenceLoading(false); setEvidenceOpen(false); setDownloading(false);
  }
  function clearScopeData() {
    epoch.current += 1; uploadAbort.current?.abort(); clearResults(); historyEpoch.current += 1;
    setDocuments([]); setDocCursor(null); setJobs([]); setJobCursor(null); setSelected([]); setCapabilities(null);
    setRecoveryChecks({});
    setError(''); setNotice(''); setHistory(null); setRevisions([]); setHistoryLoading(false); setFilter(''); setUploading(false); setRetrying(''); setCreating(false); setCreateOpen(false); setLoading(false);
  }
  function chooseOrganization(id: string) {
    clearScopeData(); scopeRef.current = { organizationId: id || undefined };
    setKnowledgeBases([]); setKbCursor(null); setKbId(''); setOrgId(id);
  }
  function chooseKnowledgeBase(id: string) {
    if (scopeRef.current.knowledgeBaseId === id) return;
    clearScopeData(); scopeRef.current = { organizationId: orgId, knowledgeBaseId: id || undefined }; setKbId(id);
  }
  useEffect(() => {
    if (window.location.pathname === '/auth/callback') void auth.completeLogin().then(() => window.history.replaceState({}, '', '/')).catch(cause => setError(errorText(cause)));
    return () => { answerAbort.current?.abort(); evidenceAbort.current?.abort(); uploadAbort.current?.abort(); };
  }, []);
  async function loadSession() {
    if (!auth.getSnapshot().authenticated) return;
    const request = ++sessionEpoch.current;
    const current = () => request === sessionEpoch.current && auth.getSnapshot().authenticated;
    setSessionLoading(true); setError('');
    try {
      const value = await api.session();
      if (current()) { setSession(value); if (value.organizations[0]) chooseOrganization(value.organizations[0].id); }
    } catch (cause) { if (current()) setError(errorText(cause)); }
    finally { if (current()) setSessionLoading(false); }
  }
  useEffect(() => {
    if (!identity.authenticated) { sessionEpoch.current += 1; setSession(null); setSessionLoading(false); chooseOrganization(''); return; }
    void loadSession();
    return () => { sessionEpoch.current += 1; };
  }, [identity.authenticated, api]);
  useEffect(() => {
    if (!orgId || !identity.authenticated) return;
    let active = true; setLoading(true);
    void api.knowledgeBases().then(page => { if (!active) return; setKnowledgeBases(page.items); setKbCursor(page.next_cursor); if (page.items[0]) { scopeRef.current = { organizationId: orgId, knowledgeBaseId: page.items[0].id }; setKbId(page.items[0].id); } }).catch(cause => { if (active) setError(errorText(cause)); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [orgId, identity.authenticated, api]);
  async function loadWorkspace() {
    if (!scopeRef.current.knowledgeBaseId) return;
    const generation = epoch.current; setLoading(true); setError('');
    const outcomes = await Promise.allSettled([api.capabilities(scopeRef.current.knowledgeBaseId), api.series(), api.jobs()]);
    if (generation !== epoch.current) return;
    const [caps, docs, jobPage] = outcomes;
    if (caps.status === 'fulfilled') setCapabilities(caps.value);
    if (docs.status === 'fulfilled') { setDocuments(docs.value.items); setDocCursor(docs.value.next_cursor); setSelected(old => old.filter(id => docs.value.items.some(item => item.id === id && ready(item)))); }
    if (jobPage.status === 'fulfilled') { setJobs(jobPage.value.items); setJobCursor(jobPage.value.next_cursor); }
    const failed = outcomes.find(item => item.status === 'rejected');
    if (failed?.status === 'rejected') setError(errorText(failed.reason));
    setLoading(false);
  }
  useEffect(() => { if (kbId && identity.authenticated) void loadWorkspace(); }, [kbId, identity.authenticated]);
  useEffect(() => {
    const pending = jobs.filter(job => ['uploading', 'queued', 'running'].includes(job.status));
    if (!pending.length || !kbId) return;
    const generation = epoch.current; let inFlight = false; let stopped = false;
    const timer = window.setInterval(() => {
      if (inFlight || stopped || document.hidden) return; inFlight = true;
      void Promise.all(pending.map(job => api.job(job.id))).then(async values => {
        if (generation !== epoch.current || stopped) return;
        if (values.some(item => ['succeeded', 'failed', 'needs_review'].includes(item.status))) {
          const page = await api.series(); if (generation === epoch.current && !stopped) { setDocuments(page.items); setDocCursor(page.next_cursor); }
        }
        if (generation === epoch.current && !stopped) setJobs(old => old.map(item => values.find(value => value.id === item.id) ?? item));
      }).catch(cause => { if (generation === epoch.current && !stopped) { setError(`进度读取暂停：${errorText(cause)}`); stopped = true; window.clearInterval(timer); } }).finally(() => { inFlight = false; });
    }, 4000);
    return () => { stopped = true; window.clearInterval(timer); };
  }, [jobs, kbId, api]);

  async function loadMore(kind: 'documents' | 'jobs' | 'knowledgeBases') {
    const generation = epoch.current; setLoading(true); setError('');
    try {
      if (kind === 'documents') { const page = await api.series(docCursor); if (generation === epoch.current) { setDocuments(old => [...old, ...page.items.filter(item => !old.some(existing => existing.id === item.id))]); setDocCursor(page.next_cursor); } }
      if (kind === 'jobs') { const page = await api.jobs(jobCursor); if (generation === epoch.current) { setJobs(old => [...old, ...page.items.filter(item => !old.some(existing => existing.id === item.id))]); setJobCursor(page.next_cursor); } }
      if (kind === 'knowledgeBases') { const page = await api.knowledgeBases(kbCursor); if (generation === epoch.current) { setKnowledgeBases(old => [...old, ...page.items]); setKbCursor(page.next_cursor); } }
    } catch (cause) { if (generation === epoch.current) setError(errorText(cause)); }
    finally { if (generation === epoch.current) setLoading(false); }
  }
  async function upload(file: File) {
    if (!kbId || !canWrite || uploading) return;
    const generation = epoch.current; const target = uploadTarget; const controller = new AbortController(); uploadAbort.current = controller;
    setUploading(true); setError(''); setNotice('');
    try {
      // Fetch the latest accepted baseline immediately before a version admission.
      const current = target ? await api.request<DocumentSeriesInfo>(`/api/v1/document-series/${target.id}`, { signal: controller.signal }) : null;
      const job = current ? await api.uploadRevision(file, current.id, current.latest_accepted_revision_no, controller.signal) : await api.upload(file, kbId, controller.signal);
      if (generation !== epoch.current) return;
      setJobs(old => [job, ...old.filter(item => item.id !== job.id)]); setNotice(`已受理“${file.name}”。完成解析与双索引后才会发布。`);
      if (target && history?.id === target.id) void showHistory(current ?? target);
      const page = await api.series(); if (generation === epoch.current) { setDocuments(page.items); setDocCursor(page.next_cursor); }
    } catch (cause) { if (generation === epoch.current && !controller.signal.aborted) setError(errorText(cause)); }
    finally { if (generation === epoch.current) setUploading(false); }
  }
  function selectDocument(item: DocumentSeriesInfo) {
    if (!ready(item) || answering) return;
    if (selected.includes(item.id)) setSelected(old => old.filter(id => id !== item.id));
    else if (selected.length < 10) setSelected(old => [...old, item.id]);
    else setError('一次问答最多选择 10 份已发布资料。');
  }
  async function ask(event: FormEvent) {
    event.preventDefault(); if (answering || !question.trim() || selectedDocs.length < 1 || selectedDocs.length > 10) return;
    clearResults(); setError(''); const generation = epoch.current; const controller = new AbortController(); answerAbort.current = controller;
    const current = () => generation === epoch.current && answerAbort.current === controller;
    setAnswering(true); setAnswerStage('正在提交问题');
    try {
      const value = await streamAnswer(api, { question: question.trim(), series_ids: selectedDocs.map(item => item.id) }, { signal: controller.signal,
        onAccepted: () => { if (current() && !controller.signal.aborted) setAnswerStage('正在检索与核验'); },
        onProgress: () => { if (current() && !controller.signal.aborted) setAnswerStage('正在生成并核验依据'); },
        onDraft: text => { if (current() && !controller.signal.aborted) { setDraft(text); setAnswerStage('待核验草稿'); } },
        onDiscard: () => { if (current()) { setDraft(''); setAnswer(null); } },
      });
      if (current() && !controller.signal.aborted) { setDraft(''); setAnswer(value); setAnswerStage(''); }
    } catch (cause) { if (current()) { setDraft(''); setAnswer(null); if (!controller.signal.aborted) setError(errorText(cause)); } }
    finally { if (current()) { setAnswering(false); setDraft(''); } }
  }
  async function openEvidence(anchor: QuoteAnchor, location: QuoteLocation) {
    evidenceAbort.current?.abort(); const controller = new AbortController(); evidenceAbort.current = controller; const generation = epoch.current;
    setEvidence(null); setEvidenceError(''); setEvidenceLoading(true); setEvidenceOpen(true); setDownloading(false);
    try {
      const verified = await api.readback(location.readback_url, controller.signal);
      const resolved = verified.locations.find(item => item.document_id === location.document_id && item.section_index === location.section_index && item.start_char === location.start_char && item.end_char === location.end_char);
      if (!resolved || verified.text !== anchor.text || verified.text_sha256 !== anchor.text_sha256) throw new Error('引用回读与答案中的定位不一致，已停止展示。');
      const content = await api.source(resolved.source_url, controller.signal);
      if (content.document_id !== resolved.document_id) throw new Error('原文版本与引用版本不一致。');
      if (generation === epoch.current && !controller.signal.aborted) setEvidence({ anchor: { ...verified, evidence_id: anchor.evidence_id }, location: resolved, content });
    } catch (cause) { if (generation === epoch.current && !controller.signal.aborted) setEvidenceError(errorText(cause)); }
    finally { if (generation === epoch.current && !controller.signal.aborted) setEvidenceLoading(false); }
  }
  async function openCitation(evidenceId: string) {
    const existing = answer?.claims.flatMap(claim => claim.anchors).find(anchor => anchor.evidence_id === evidenceId && anchor.locations.length > 0);
    if (existing) { await openEvidence(existing, existing.locations[0]); return; }
    const item = answer?.retrieval.evidence.find(value => value.evidence_id === evidenceId);
    const source = item?.sources[0];
    if (!item || !source) { setEvidenceError('答案没有返回这组依据的可回读定位。'); setEvidenceOpen(true); return; }
    evidenceAbort.current?.abort(); const controller = new AbortController(); evidenceAbort.current = controller; const generation = epoch.current;
    setEvidence(null); setEvidenceError(''); setEvidenceLoading(true); setEvidenceOpen(true); setDownloading(false);
    try {
      const url = `/api/v1/documents/${source.document_id}/chunk-sets/${source.chunk_set_id}/indexes/${source.index_id}/citations/${source.chunk_id}?start_char=0&end_char=${Array.from(item.text).length}&text_sha256=${item.text_sha256}`;
      const anchor = await api.readback(url, controller.signal); const location = anchor.locations[0];
      if (!location || anchor.text !== item.text || anchor.text_sha256 !== item.text_sha256) throw new Error('检索依据与原文回读不一致，已停止展示。');
      const content = await api.source(location.source_url, controller.signal);
      if (content.document_id !== location.document_id) throw new Error('原文版本与引用版本不一致。');
      if (generation === epoch.current && !controller.signal.aborted) setEvidence({ anchor: { ...anchor, evidence_id: evidenceId }, location, content });
    } catch (cause) { if (generation === epoch.current && !controller.signal.aborted) setEvidenceError(errorText(cause)); }
    finally { if (generation === epoch.current && !controller.signal.aborted) setEvidenceLoading(false); }
  }
  async function downloadOriginal() {
    const controller = evidenceAbort.current;
    if (!evidence || !controller || downloading) return;
    const generation = epoch.current; const location = evidence.location;
    const current = () => generation === epoch.current && evidenceAbort.current === controller && !controller.signal.aborted;
    setDownloading(true); setEvidenceError('');
    try { const blob = await api.original(location.original_url, controller.signal); if (!current()) return; const url = URL.createObjectURL(blob); const link = document.createElement('a'); link.href = url; link.download = location.filename; document.body.appendChild(link); link.click(); link.remove(); window.setTimeout(() => URL.revokeObjectURL(url), 1000); }
    catch (cause) { if (current()) setEvidenceError(errorText(cause)); }
    finally { if (current()) setDownloading(false); }
  }
  async function showHistory(item: DocumentSeriesInfo, before?: number) {
    const request = ++historyEpoch.current; const generation = epoch.current; setHistory(item); setHistoryLoading(true); setHistoryError(''); if (!before) { setRevisions([]); setRevisionCursor(null); }
    try {
      const [latest, page] = await Promise.all([api.request<DocumentSeriesInfo>(`/api/v1/document-series/${encodeURIComponent(item.id)}`), api.revisions(item.id, before)]);
      if (generation === epoch.current && request === historyEpoch.current) { setHistory(latest); setRevisions(old => before ? [...old, ...page.items] : page.items); setRevisionCursor(page.next_before_revision_no); }
    }
    catch (cause) { if (generation === epoch.current && request === historyEpoch.current) setHistoryError(errorText(cause)); }
    finally { if (generation === epoch.current && request === historyEpoch.current) setHistoryLoading(false); }
  }
  async function createKnowledgeBase(event: FormEvent) {
    event.preventDefault(); if (!newName.trim() || org?.role !== 'admin') return; const generation = epoch.current; setCreating(true); setCreateError('');
    try { const value = await api.createKnowledgeBase({ name: newName.trim(), description: newDescription.trim() }); if (generation === epoch.current) { setKnowledgeBases(old => [...old, value]); setCreateOpen(false); setNewName(''); setNewDescription(''); chooseKnowledgeBase(value.id); } }
    catch (cause) { if (generation === epoch.current) setCreateError(errorText(cause)); }
    finally { if (generation === epoch.current) setCreating(false); }
  }
  async function checkRecovery(job: IngestionJobInfo) {
    if (!canWrite || !['failed', 'needs_review'].includes(job.status)) return;
    const generation = epoch.current; const key = recoveryKey(job); const request = ++recoveryRequest.current;
    setRecoveryChecks(old => ({ ...old, [key]: { request, loading: true } }));
    try {
      const decision = await api.request<RecoveryDecision>(`/api/v1/ingestion-jobs/${job.id}/recovery`);
      if (generation !== epoch.current) return;
      if (decision.current_attempt !== job.attempt_no) throw new Error('任务执行代次已变化，请刷新任务后重新检查。');
      setRecoveryChecks(old => old[key]?.request === request ? { ...old, [key]: { request, loading: false, decision } } : old);
    } catch (cause) {
      if (generation === epoch.current) setRecoveryChecks(old => old[key]?.request === request ? { ...old, [key]: { request, loading: false, error: errorText(cause) } } : old);
    }
  }
  function recoveryControls(job: IngestionJobInfo) {
    if (!canWrite || !['failed', 'needs_review'].includes(job.status)) return null;
    const check = recoveryChecks[recoveryKey(job)];
    return <div className="job-recovery"><button className="text-button" disabled={check?.loading || Boolean(retrying)} onClick={() => void checkRecovery(job)}>{check?.loading ? '正在检查…' : check ? '重新检查恢复条件' : '检查恢复条件'}</button>{check?.decision?.allowed === true && <button className="text-button" disabled={Boolean(retrying)} onClick={() => void retryJob(job)}>{retrying === job.id ? '提交中…' : '人工重试'}</button>}{check?.decision?.allowed === false && <p className="job-footnote" role="status">{recoveryBlockedReason(check.decision.blocked_reason)}</p>}{check?.error && <p className="job-footnote" role="alert">恢复条件检查未完成：{check.error} 可手动重新检查。</p>}</div>;
  }
  async function retryJob(job: IngestionJobInfo) {
    const recovery = recoveryChecks[recoveryKey(job)];
    if (!canWrite || retrying || !['failed', 'needs_review'].includes(job.status) || recovery?.loading || recovery?.decision?.allowed !== true || recovery.decision.current_attempt !== job.attempt_no) return;
    const generation = epoch.current; setRetrying(job.id); setError('');
    const intent = `${orgId}:${kbId}:${job.id}:${job.attempt_no}`;
    const key = retryKeys.current.get(intent) ?? newIdempotencyKey(); retryKeys.current.set(intent, key);
    try { const value = await api.request<IngestionJobInfo>(`/api/v1/ingestion-jobs/${job.id}/retry`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key }, body: JSON.stringify({ expected_attempt_no: job.attempt_no }) }); if (generation === epoch.current) { setJobs(old => old.map(item => item.id === value.id ? value : item)); setNotice('已提交人工重试，处理阶段以服务端进度为准。'); } }
    catch (cause) { if (generation === epoch.current) { const request = ++recoveryRequest.current; setError(errorText(cause)); setRecoveryChecks(old => ({ ...old, [recoveryKey(job)]: { request, loading: false, error: '恢复请求未受理，请重新检查恢复条件。' } })); } }
    finally { if (generation === epoch.current) setRetrying(''); }
  }

  return <div className="workbench">
    <aside className="sidebar" aria-label="工作空间导航">
      <a className="brand" href="/" aria-label="DocMind 首页"><span className="brand-mark"><Icon name="book" size={24} /></span><span>DocMind<small>企业知识工作台</small></span></a>
      <div className="workspace-picker"><label htmlFor="organization">工作组织</label><select id="organization" value={orgId} onChange={event => chooseOrganization(event.target.value)} disabled={!session}><option value="">{sessionLoading ? '正在读取组织…' : '请选择组织'}</option>{session?.organizations.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select>{org && <span className="organization-role">{org.role === 'admin' ? '组织管理员' : '组织成员'}</span>}</div>
      <div className="sidebar-section-title"><span>知识库</span>{org?.role === 'admin' && <button className="sidebar-icon" aria-label="创建知识库" onClick={() => { setCreateError(''); setCreateOpen(true); }}><Icon name="plus" size={16} /></button>}</div>
      <nav className="kb-navigation" aria-label="知识库">{knowledgeBases.map(item => <button key={item.id} className={`kb-item ${kbId === item.id ? 'active' : ''}`} onClick={() => chooseKnowledgeBase(item.id)} aria-current={kbId === item.id ? 'page' : undefined}><Icon name="book" size={17} /><span>{item.name}</span>{kbId === item.id && <span className="active-dot" />}</button>)}{knowledgeBases.length === 0 && <p className="sidebar-hint">{identity.authenticated ? orgId ? '暂无可访问的知识库' : '选择组织后查看知识库' : '登录后显示你的知识库'}</p>}{kbCursor && <button className="sidebar-more" disabled={loading} onClick={() => void loadMore('knowledgeBases')}>加载更多知识库</button>}</nav>
      <div className="sidebar-note"><span className="tiny-square" /><p>知识有出处<br /><span>答案可追溯</span></p></div>
      <footer className="account"><span className="avatar">{(session?.display_name ?? identity.displayName ?? '访客').slice(0, 1)}</span><div><strong>{session?.display_name ?? identity.displayName ?? '尚未登录'}</strong><span>{identity.authenticated ? '身份服务已连接' : '使用企业身份登录'}</span></div><button className="sidebar-icon" title={identity.authenticated ? '退出登录' : '登录'} aria-label={identity.authenticated ? '退出登录' : '登录'} onClick={() => { clearResults(); void (identity.authenticated ? auth.logout() : auth.login()).catch(cause => setError(errorText(cause))); }}><Icon name={identity.authenticated ? 'logout' : 'arrow'} size={17} /></button></footer>
    </aside>
    <div className="main-shell">
      <header className="topbar"><div className="breadcrumb"><span>{org?.name ?? '工作空间'}</span><Icon name="chevron" size={13} /><strong>{kb?.name ?? '知识库'}</strong></div><div className="topbar-tools"><span className="workspace-state"><span className={`connection-dot ${identity.authenticated ? 'connected' : ''}`} />{identity.authenticated ? canWrite ? '可编辑' : capabilities ? '只读访问' : '正在核对权限' : '等待登录'}</span><button className="icon-button" aria-label="查看来源核验" onClick={() => setEvidenceOpen(true)}><Icon name="link" /></button></div></header>
      <main className="main-content" id="main-content">
        <section className="workspace-heading"><div><span className="eyebrow">KNOWLEDGE WORKSPACE</span><h1>{kb?.name ?? '知识工作台'}</h1><p>{kb?.description || '将资料整理为可提问、可核验的团队知识。'}</p></div>{canWrite && <button className="primary-button" disabled={uploading} onClick={() => { setUploadTarget(null); fileInput.current?.click(); }}><Icon name="upload" size={16} />{uploading ? '正在上传…' : '上传资料'}</button>}</section>
        <div className="tabs" role="tablist" aria-label="工作台视图" onKeyDown={event => { if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return; event.preventDefault(); const next = event.key === "Home" ? "documents" : event.key === "End" ? "answer" : tab === "documents" ? "answer" : "documents"; setTab(next); document.getElementById(`${next}-tab`)?.focus(); }}><button id="documents-tab" role="tab" tabIndex={tab === "documents" ? 0 : -1} aria-selected={tab === 'documents'} aria-controls="documents-panel" className={tab === 'documents' ? 'active' : ''} onClick={() => setTab('documents')}><Icon name="file" size={17} />资料库{documents.length > 0 && <span className="tab-count">{documents.length}</span>}</button><button id="answer-tab" role="tab" tabIndex={tab === "answer" ? 0 : -1} aria-selected={tab === 'answer'} aria-controls="answer-panel" className={tab === 'answer' ? 'active' : ''} onClick={() => setTab('answer')}><Icon name="message" size={17} />知识问答</button><span className="tabs-tail">{kbId ? '当前知识库范围' : '企业知识库与 RAG 平台'}</span></div>
        {error && <div className="notice error" role="alert"><Icon name="alert" size={17} /><span>{error}</span><button className="icon-button" onClick={() => setError('')} aria-label="关闭错误提示"><Icon name="close" size={15} /></button></div>}
        {notice && <div className="notice info" role="status"><Icon name="check" size={17} /><span>{notice}</span><button className="icon-button" onClick={() => setNotice('')} aria-label="关闭操作提示"><Icon name="close" size={15} /></button></div>}
        {!identity.authenticated ? <section className="login-state"><div className="login-emblem"><Icon name="book" size={37} /></div><span className="eyebrow">你的团队知识，从这里连接</span><h2>登录企业知识工作台</h2><p>在组织权限范围内管理资料、提出问题，<br />并回到原文核验答案。</p><button className="primary-button" onClick={() => void auth.login().catch(cause => setError(errorText(cause)))}>使用企业身份登录<Icon name="arrow" size={17} /></button><div className="login-capabilities"><span><Icon name="file" size={15} />版本化资料</span><span><Icon name="message" size={15} />有据问答</span><span><Icon name="link" size={15} />原文核验</span></div></section> : !kbId ? <section className="empty-state"><Icon name="book" size={34} /><h2>{sessionLoading || loading ? '正在读取工作空间' : !session ? '会话暂未加载' : orgId ? '还没有可访问的知识库' : '选择一个工作组织'}</h2><p>{!session ? sessionLoading ? '正在核对企业身份与组织成员关系。' : '未能读取当前登录身份的工作会话。重新加载后可继续访问组织与知识库。' : orgId ? org?.role === 'admin' ? '创建知识库后，即可上传团队资料。' : '请联系组织管理员授予知识库访问权限。' : '从左侧选择你已加入的组织。'}</p>{!session && <button className="secondary-button" disabled={sessionLoading} onClick={() => void loadSession()}><Icon name="refresh" size={16} />{sessionLoading ? '正在加载会话…' : '重新加载会话'}</button>}{org?.role === 'admin' && <button className="primary-button" onClick={() => setCreateOpen(true)}><Icon name="plus" size={16} />创建知识库</button>}</section> : <>
          {tab === 'documents' ? <section role="tabpanel" id="documents-panel" aria-labelledby="documents-tab" className="documents-panel">
            <div className="panel-toolbar"><div><h2>团队资料</h2><p>发布后的资料可加入问答范围</p></div><div className="toolbar-actions"><label className="search-field"><Icon name="search" size={16} /><input value={filter} onChange={event => setFilter(event.target.value)} placeholder="筛选已加载资料" aria-label="按名称筛选已加载资料" /></label><button className="icon-button outlined" disabled={loading || answering} aria-label="刷新资料和任务" onClick={() => void loadWorkspace()}><Icon name="refresh" size={16} /></button></div></div>
            {loading && documents.length === 0 ? <div className="list-loading" role="status"><span className="loading-mark" />正在读取资料与任务…</div> : documents.length === 0 ? <div className="empty-state document-empty"><div className="empty-file"><Icon name="file" size={34} /></div><h3>把第一份资料放进知识库</h3><p>{canWrite ? '上传原文件，系统将解析内容并建立检索索引。' : '资料发布后会出现在这里。你可以向管理员申请编辑权限。'}</p>{canWrite && <button className="secondary-button" disabled={uploading} onClick={() => { setUploadTarget(null); fileInput.current?.click(); }}><Icon name="upload" size={16} />选择资料</button>}<span className="empty-footnote">当前解析器支持 PDF、DOCX、TXT、Markdown</span></div> : <div className="document-list"><div className="document-list-head"><span>资料名称</span><span>发布状态</span><span>更新时间</span><span>操作</span></div>{filtered.map(item => { const status = publicationStatus(item); return <article key={item.id} className="document-row"><div className="document-name"><span className="document-glyph"><Icon name="file" size={22} /></span><div><button className="document-title" onClick={() => void showHistory(item)}>{item.name}</button><span className="document-description">{item.current_revision ? fileSize(item.current_revision.size_bytes) : '原文件'}<span>·</span>{ready(item) ? `当前发布 v${item.current_ready_revision_no}` : '尚无可问答版本'}{item.latest_accepted_revision_no > (item.current_ready_revision_no ?? 0) && ready(item) && <span>· {status.newerNotice}</span>}</span></div></div><div><span className={`status-tag ${status.tone}`}>{ready(item) ? <Icon name="check" size={11} /> : <span className="status-dot" />}{status.label}</span></div><time dateTime={item.updated_at}>{readableDate(item.updated_at)}</time><div className="document-actions"><button className="text-button" onClick={() => void showHistory(item)}>版本</button><button className="icon-button" aria-label={`将${item.name}加入问答`} disabled={!ready(item) || answering} onClick={() => { if (!selected.includes(item.id)) selectDocument(item); setTab('answer'); }}><Icon name="message" size={17} /></button></div></article>; })}{filtered.length === 0 && <p className="filter-empty">已加载资料中没有匹配的名称。</p>}</div>}
            <div className="list-footer"><span>{documents.length > 0 ? `已加载 ${documents.length} 份资料 · 按资料 ID 游标分页` : '文件发布前不会用于正式问答'}</span>{docCursor && <button className="text-button" disabled={loading} onClick={() => void loadMore('documents')}>加载更多<Icon name="chevron" size={13} /></button>}</div>
            {jobs.length > 0 && <section className="jobs-section" aria-label="入库任务"><header><div><span className="eyebrow">INGESTION</span><h2>入库任务</h2></div><span className="subtle">阶段进度由服务端返回</span></header><div className="job-list">{jobs.map(job => <article key={job.id} className="job-row"><div className="job-top"><div><strong>{job.filename}</strong><span className={`status-tag ${job.status === 'succeeded' ? 'ready' : ['failed', 'needs_review'].includes(job.status) ? 'warning-tag' : 'pending'}`}>{stateLabels[job.status]}</span></div><span className="job-attempt">v{job.revision_no} · 第 {job.attempt_no} 次处理</span></div><div className="job-progress-line"><span>{stageLabels[job.stage] ?? job.stage}</span><progress max={job.progress.total_stages} value={job.progress.completed_stages} aria-label={`${job.filename}已完成阶段`} /><span className="mono">{job.progress.completed_stages}/{job.progress.total_stages}</span></div>{(job.failure_code || job.last_dispatch_error_code) && <div className="job-error"><span>错误代码：{job.failure_code ?? job.last_dispatch_error_code}</span></div>}{recoveryControls(job)}{job.status === 'succeeded' && <p className="job-footnote">任务执行完成；可问答状态以资料的当前发布版本为准。</p>}</article>)}</div>{jobCursor && <button className="text-button more-jobs" disabled={loading} onClick={() => void loadMore('jobs')}>加载更多任务</button>}</section>}
          </section> : <section role="tabpanel" id="answer-panel" aria-labelledby="answer-tab" className="answer-panel">
            <div className="answer-sources"><div className="source-selector-title"><div><h2>问答范围 <span>{selectedDocs.length} / 10</span></h2><p>选择至少 1 份已发布资料</p></div><button className="text-button" disabled={answering || selected.length === 0} onClick={() => setSelected([])}>清空选择</button></div>{documents.filter(ready).length > 0 ? <div className="source-options">{documents.filter(ready).map(item => <label key={item.id} className={`source-option ${selected.includes(item.id) ? 'selected' : ''}`}><input type="checkbox" checked={selected.includes(item.id)} onChange={() => selectDocument(item)} disabled={answering || (!selected.includes(item.id) && selected.length >= 10)} /><Icon name="file" size={15} /><span>{item.name}</span><small>v{item.current_ready_revision_no}</small></label>)}</div> : <p className="no-ready">暂无可问答资料。请等待资料完整入库并发布，或返回资料库查看任务。</p>}{docCursor && <button className="text-button" disabled={loading} onClick={() => void loadMore('documents')}>加载更多可选资料</button>}</div>
            <div className="answer-body" aria-live="polite">{answering ? <div className="answer-output draft-output"><span className="answer-label"><span className="loading-mark" />{answerStage}</span><p className="draft-warning">生成内容是待核验草稿。只有完整接收最终答案与结束事件后，才展示正式答案和引用。</p>{draft && <p className="answer-text">{draft}</p>}</div> : answer ? <article className="answer-output"><div className="answer-label"><span className={`status-tag ${answer.status === 'answered' ? 'ready' : 'warning-tag'}`}><Icon name={answer.status === 'answered' ? 'check' : 'alert'} size={13} />{answer.status === 'answered' ? '最终答案' : '没有可靠答案'}</span><span className="answer-request mono">{answer.request_id.slice(0, 8)}</span></div><p className="answer-text">{answer.answer}</p>{answer.status === 'insufficient_evidence' && <p className="notice warning">当前资料不足以支持可靠结论。可调整问题或选择其他已发布资料后，再手动发起问答。</p>}{answer.claims.length > 0 && <div className="claims"><h3>结论与依据</h3>{answer.claims.map(claim => <div className="claim" key={claim.claim_id}><p>{claim.text}</p><div className="citation-buttons">{claim.anchors.flatMap((anchor, ai) => anchor.locations.map((location, li) => <button className={`citation-button ${evidence?.location.readback_url === location.readback_url ? 'selected' : ''}`} key={`${ai}-${li}`} onClick={() => void openEvidence(anchor, location)}><Icon name="link" size={13} /><span>{anchor.evidence_id ?? '引用'} · {location.filename}{location.page_number ? ` · p.${location.page_number}` : ''}</span><Icon name="chevron" size={12} /></button>))}</div></div>)}</div>}{answer.citations.length > 0 && <div className="answer-evidence-list"><h3>检索依据</h3><div className="citation-buttons">{answer.citations.map(citation => <button className="citation-button" key={citation.evidence_id} onClick={() => void openCitation(citation.evidence_id)}><Icon name="link" size={13} /><span>{citation.evidence_id} · {citation.sources[0]?.filename ?? "查看依据"}</span><Icon name="chevron" size={12} /></button>)}</div></div>}</article> : <div className="answer-empty"><span className="answer-empty-icon"><Icon name="message" size={31} /></span><h2>从资料中寻找答案</h2><p>先选择问答范围，再提出具体问题。<br />答案将附上可回读的原文依据。</p><div className="answer-guidance"><span><Icon name="file" size={14} />选择已发布资料</span><Icon name="chevron" size={12} /><span><Icon name="message" size={14} />提出问题</span><Icon name="chevron" size={12} /><span><Icon name="link" size={14} />核对来源</span></div></div>}</div>
            <form className="question-form" onSubmit={ask}><label htmlFor="question">向当前资料提问</label><textarea id="question" value={question} onChange={event => setQuestion(event.target.value)} disabled={answering} placeholder="例如：这份制度中，差旅费用的审批流程是什么？" maxLength={20000} rows={3} /><div className="question-bottom"><span>{selectedDocs.length ? `基于已选 ${selectedDocs.length} 份资料` : '请先选择至少 1 份已发布资料'}</span>{answering ? <button className="secondary-button" type="button" onClick={() => { clearResults(); setNotice('本次问答已取消，待核验草稿已清除。不会自动重连。'); }}><Icon name="close" size={15} />取消问答</button> : <button className="primary-button" type="submit" disabled={!question.trim() || selectedDocs.length === 0 || !capabilities?.read}>发送问题<Icon name="arrow" size={17} /></button>}</div></form><p className="answer-disclaimer">答案可能存在遗漏，请结合原文核验。问答中断后不会自动重连或重新调用模型。</p>
          </section>}
        </>}
        <input ref={fileInput} type="file" className="visually-hidden" tabIndex={-1} disabled={!canWrite || uploading} accept=".pdf,.docx,.txt,.md" aria-label="选择上传的资料文件" onChange={event => { const file = event.target.files?.[0]; event.target.value = ''; if (file) void upload(file); }} />
      </main>
      <footer className="workspace-footer"><span>DocMind · 企业知识库</span><span>资料 · 检索 · 核验</span></footer>
    </div>
    <EvidencePanel view={evidence} loading={evidenceLoading} error={evidenceError} open={evidenceOpen} onClose={() => setEvidenceOpen(false)} onDownload={() => void downloadOriginal()} downloading={downloading} />
    {createOpen && <Modal title="创建知识库" onClose={() => { if (!creating) setCreateOpen(false); }}><form onSubmit={createKnowledgeBase}><p className="modal-description">为“{org?.name}”建立一个独立的资料与问答空间。</p><label htmlFor="kb-name">知识库名称</label><input id="kb-name" required maxLength={200} value={newName} onChange={event => setNewName(event.target.value)} placeholder="例如：团队制度与流程" autoFocus disabled={creating} /><label htmlFor="kb-description">说明 <span>可选</span></label><textarea id="kb-description" maxLength={10000} rows={3} value={newDescription} onChange={event => setNewDescription(event.target.value)} placeholder="说明这里收录哪些资料" disabled={creating} />{createError && <p className="notice error" role="alert">{createError}</p>}<div className="modal-actions"><button className="secondary-button" type="button" disabled={creating} onClick={() => setCreateOpen(false)}>取消</button><button className="primary-button" disabled={creating || !newName.trim()}>{creating ? '正在创建…' : '创建知识库'}</button></div></form></Modal>}
    {history && <Modal title="版本历史" onClose={() => { historyEpoch.current += 1; setHistory(null); }}><div className="history-heading"><Icon name="file" size={24} /><div><h3>{history.name}</h3><p>{ready(history) ? `当前可问答版本 v${history.current_ready_revision_no}` : '尚无可问答版本'} · 最新受理 v{history.latest_accepted_revision_no}</p></div></div><p className="notice info">新版本处理期间，当前成功发布的版本继续用于问答。只有完整入库后才切换。任务完成后可刷新版本记录，查看最新发布状态。</p>{canWrite && <button className="secondary-button history-upload" disabled={uploading} onClick={() => { setUploadTarget(history); fileInput.current?.click(); }}><Icon name="upload" size={16} />{uploading ? '正在上传…' : '上传新版本'}</button>}<button className="text-button" disabled={historyLoading} onClick={() => void showHistory(history)}><Icon name="refresh" size={16} />刷新版本记录</button>{historyError && <p className="notice error" role="alert">{historyError}</p>}<div className="revision-list">{revisions.map(revision => <article className="revision-row" key={revision.id}><span className="revision-number mono">v{revision.revision_no}</span><div><strong>{revision.filename}</strong><span>{fileSize(revision.size_bytes)} · {readableDate(revision.created_at)}</span></div><span className={`status-tag ${revision.state === 'ready' ? 'ready' : ['failed', 'needs_review'].includes(revision.state) ? 'warning-tag' : 'pending'}`}>{stateLabels[revision.state]}</span></article>)}</div>{historyLoading && <p role="status" className="subtle">正在读取版本记录…</p>}{revisionCursor && <button className="text-button" disabled={historyLoading} onClick={() => void showHistory(history, revisionCursor)}>加载更早版本<Icon name="chevron" size={13} /></button>}</Modal>}
  </div>;
}
