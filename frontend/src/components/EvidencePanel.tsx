import type { DocumentContent, QuoteAnchor, QuoteLocation } from '../lib/contracts.ts';
import { useEffect, useRef } from 'react';
import { Icon } from './Icons.tsx';

export interface EvidenceView { anchor: QuoteAnchor; location: QuoteLocation; content: DocumentContent }
export function EvidencePanel({ view, loading, error, open, onClose, onDownload, downloading }: { view: EvidenceView | null; loading: boolean; error: string; open: boolean; onClose: () => void; onDownload: () => void; downloading: boolean }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (!open) return; const previous = document.activeElement; heading.current?.focus(); return () => { if (previous instanceof HTMLElement && previous.isConnected) previous.focus(); }; }, [open]);
  const section = view?.content.sections[view.location.section_index - 1];
  const chars = Array.from(section?.text ?? '');
  const valid = Boolean(view && section && chars.slice(view.location.start_char, view.location.end_char).join('') === view.location.text);
  return <aside className={`evidence-dock ${open ? 'is-open' : ''}`} aria-labelledby="evidence-title">
    <header className="dock-header"><div><span className="eyebrow">EVIDENCE / 原文对照</span><h2 id="evidence-title" ref={heading} tabIndex={-1}>来源核验</h2></div><button className="icon-button dock-close" onClick={onClose} aria-label="关闭来源核验"><Icon name="close" /></button></header>
    {loading ? <div className="dock-empty" role="status"><span className="loading-mark" /><h3>正在回读引用</h3><p>核对引用片段，再读取对应版本的原文。</p></div> : error ? <div className="dock-empty error-text" role="alert"><Icon name="alert" size={27} /><h3>原文暂不可用</h3><p>{error}</p></div> : !view ? <div className="dock-empty"><div className="source-symbol"><Icon name="link" size={27} /></div><h3>让每个结论有据可查</h3><p>提问后，点击答案下的引用。这里会显示原文、页码与精确引文。</p><div className="dock-rule" /><span className="subtle">引用来自当前权限可访问的文档版本</span></div> : <>
      <div className="source-meta"><span className="status-tag ready"><Icon name="check" size={12} /> 引用已回读</span><h3>{view.location.filename}</h3><div className="source-location">{view.location.page_number ? `第 ${view.location.page_number} 页` : `第 ${view.location.section_index} 节`}{view.location.heading && <span> · {view.location.heading}</span>}</div><button className="text-button" onClick={onDownload} disabled={downloading}><Icon name="download" size={15} />{downloading ? '正在下载…' : '下载此版本原件'}</button></div>
      <section className="quote-card" aria-label="精确引文"><span className="eyebrow">精确引文 {view.anchor.evidence_id ?? ''}</span><blockquote>{view.location.text}</blockquote></section>
      <div className="source-reading"><div className="reading-label">原文上下文 <span>不可变版本</span></div>{section ? <p className="source-text">{valid ? <>{chars.slice(0, view.location.start_char).join('')}<mark>{chars.slice(view.location.start_char, view.location.end_char).join('')}</mark>{chars.slice(view.location.end_char).join('')}</> : section.text}</p> : <p className="subtle">原文返回中未找到对应节，精确引文已通过回读接口核对。</p>}{!valid && section && <p className="notice warning">此段原文与定位内容不一致，已停止高亮。请以回读引文为准。</p>}{view.location.warning_codes.length > 0 && <div className="notice warning">来源提示：{view.location.warning_codes.join('、')}</div>}</div>
    </>}
    <footer className="dock-footer"><span className="tiny-square" /> 权限校验 · 版本定位 · 原文回读</footer>
  </aside>;
}
