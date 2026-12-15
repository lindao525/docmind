import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { loadRuntimeConfig } from './lib/runtime-config.ts';
import './styles.css';

const root = document.getElementById('root');
if (!root) throw new Error('DocMind workspace root is missing');
const workspace = createRoot(root);
let bootstrapGeneration = 0;

async function bootstrap() {
  const attempt = ++bootstrapGeneration;
  workspace.render(<main aria-busy="true"><h1>DocMind 工作台</h1><p role="status">正在加载工作台公开配置……</p></main>);
  try {
    await loadRuntimeConfig();
    if (attempt !== bootstrapGeneration) return;
    // App creates its auth manager at module initialization, after validation succeeds.
    const { default: App } = await import('./App.tsx');
    if (attempt !== bootstrapGeneration) return;
    workspace.render(<StrictMode><App /></StrictMode>);
  } catch {
    if (attempt !== bootstrapGeneration) return;
    workspace.render(<main><h1>DocMind 工作台暂时无法启动</h1><p role="alert">公开配置加载或校验失败，请检查部署配置后手动重试。</p><button onClick={() => { void bootstrap(); }}>重新加载配置</button></main>);
  }
}

void bootstrap();
