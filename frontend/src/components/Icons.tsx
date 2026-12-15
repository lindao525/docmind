import type { CSSProperties } from 'react';

export type IconName = 'book' | 'file' | 'message' | 'upload' | 'arrow' | 'check' | 'chevron' | 'close' | 'search' | 'plus' | 'logout' | 'link' | 'download' | 'refresh' | 'alert' | 'layers';
const paths: Record<IconName, string> = {
  book: 'M4 4h7c1 0 1 1 1 1s0-1 1-1h7v15h-7c-1 0-1 1-1 1s0-1-1-1H4V4Zm8 1v15',
  file: 'M6 3h8l4 4v14H6V3Zm8 0v5h4M9 12h6M9 16h6',
  message: 'M4 4h16v12H9l-5 4V4Zm4 5h8M8 12h5',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6',
  arrow: 'M4 12h15m-6-6 6 6-6 6', check: 'm5 12 4 4L19 6',
  chevron: 'm9 5 7 7-7 7', close: 'm6 6 12 12M6 18 18 6',
  search: 'M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13Zm5 12 5 5',
  plus: 'M12 4v16M4 12h16', logout: 'M10 4H4v16h6m4-13 5 5-5 5m-6-5h11',
  link: 'm9 15 6-6m-8 4-2 2a4 4 0 0 0 6 6l3-3M10 6l3-3a4 4 0 0 1 6 6l-2 2',
  download: 'M12 3v13m-5-5 5 5 5-5M4 18v3h16v-3',
  refresh: 'M20 8a8 8 0 0 0-14-3L3 8m0-5v5h5m-4 8a8 8 0 0 0 14 3l3-3m0 5v-5h-5',
  alert: 'm12 3 10 18H2L12 3Zm0 6v5m0 3v1',
  layers: 'm12 3 10 5-10 5L2 8l10-5Zm-9 10 9 5 9-5M3 18l9 5 9-5',
};
export function Icon({ name, size = 18, style }: { name: IconName; size?: number; style?: CSSProperties }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" style={style}><path d={paths[name]} /></svg>;
}
