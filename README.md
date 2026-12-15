# DocMind

企业级知识库与 RAG 问答平台，包含多格式文档解析、分块与向量/混合检索、重排序、引用溯源、异步入库与版本一致性、OIDC 组织权限隔离、流式 SSE 问答、缓存限流及可观测性体系。

## 核心架构与特性

- **文档解析与分块**：支持 Markdown、TXT、PDF、DOCX 统一解析与进程隔离；支持标题上下文保留、表格表头识别、可版本化分块策略与原文区间追溯。
- **混合检索与重排序**：基于 Qdrant 向量检索与 OpenSearch BM25 关键词检索的 RRF 混合检索，支持查询改写（`rewrite_query`）与两阶段重排序（`rerank`）。
- **可信回答与流式输出**：`POST /api/v1/retrieval/search`、`POST /api/v1/answers` 与原生 SSE 流式问答 `POST /api/v1/answers/stream`，支持逐字引用回读、证据不足拒答、客户端断连取消与模型并发/预算门禁。
- **异步入库、版本与删除一致性**：基于事务 Outbox + Redis Streams + Linux prefork Worker 的异步管线，支持幂等键（`Idempotency-Key`）、物理版本单调发布、全版本安全删除与索引一致性修复。
- **身份认证与租户隔离**：集成 Keycloak OIDC（授权码 + PKCE）、JWT/JWKS 校验、组织与知识库角色权限（管理员 / 编辑者 / 只读），以及受控访问缓存与三维限流。
- **前端工作台与可观测性**：提供 React + TypeScript 工作台、服务端 Request ID / Trace 跨进程传播、隐私过滤 OTLP 网关、Prometheus/Tempo/Grafana 观测栈及仓库发布安全审计脚本。

## 本地环境与依赖安装

开发环境使用 Python 3.11、`uv` 与 Node.js，从项目根目录执行：

```powershell
uv sync --locked
if (-not (Test-Path -LiteralPath '.env')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env'
}
```

前端工作台依赖安装与构建：

```powershell
Set-Location frontend
npm ci
npm run build
```

## 服务初始化与运行

### 1. 初始化本地配置与基础服务

```powershell
uv run --locked python -m scripts.init_local_env
docker compose up -d
uv run --locked python -m scripts.bootstrap_storage
uv run --locked alembic upgrade head
```

所有生成的本地凭据与运行时文件均存放在被 Git 忽略的 `.env` 与 `data/` 中；模型 API Host/Key 仅在本地 `.env` 中配置。

### 2. 启动后端 API、Worker 与前端开发服务

后端 API（默认固定监听 `127.0.0.1:18000`）：

```powershell
uv run --locked uvicorn app.main:app --reload --host 127.0.0.1 --port 18000 --no-access-log
```

前端工作台（`http://127.0.0.1:5173/`，通过 Vite 代理访问 `18000` 端口后端）：

```powershell
Set-Location frontend
npm run dev
```

相关本机管理与文档入口：

- 健康检查：<http://127.0.0.1:18000/health>
- 交互式 API 文档：<http://127.0.0.1:18000/docs>（已配置 Keycloak 授权码 + PKCE）
- OpenAPI 描述：<http://127.0.0.1:18000/openapi.json>
- Keycloak 管理界面：<http://127.0.0.1:18080/admin/>
- Grafana：<http://127.0.0.1:13000>

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `app/` | FastAPI 后端服务、解析/检索/生成/缓存/认证/观测核心模块 |
| `frontend/` | React + TypeScript 前端工作台与 Vite 配置 |
| `migrations/` | Alembic 数据库表结构迁移 |
| `scripts/` | 本地初始化、索引同步、评测基准、安全审计与 CI 工具脚本 |
| `tests/` | 单元测试、契约测试与隔离回归测试 |
| `deploy/` | 容器构建配置、发布清单与 CI 策略配置 |
| `datasets/` / `examples/` | 脱敏评测数据集与示例文档 |

## 代码检查与发布审计

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked python -m scripts.audit_repository --root .
```
