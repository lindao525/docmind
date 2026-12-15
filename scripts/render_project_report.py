"""Deterministic, offline Markdown presentation of already verified report facts.

This module reads no files and performs no service calls. Source references are
plain escaped labels, never executable Markdown links. Only explicitly selected
aggregate fields are rendered; raw questions, answers and ledger rows stay out.
"""

from __future__ import annotations

import html
import math
from datetime import date
from typing import Any


def _text(value: Any) -> str:
    if value is None:
        return "未记录"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (dict, list, tuple)):
        return "结构化记录（见来源）"
    normalized = " ".join(str(value).split())
    return "".join(
        f"&#{ord(character)};" if character in "\\|[]`*_#~!" else html.escape(character, quote=True)
        for character in normalized
    )


def _num(value: Any, places: int = 4) -> str:
    if value is None:
        return "未记录／不适用"
    if type(value) is int:
        return str(value)
    if type(value) is float and math.isfinite(value):
        return f"{value:.{places}f}"
    raise ValueError("report number must be finite")


def _money(value: Any) -> str:
    """Format integer micro-CNY without any binary floating point conversion."""
    if value is None:
        return "未记录"
    if type(value) is not int:
        raise ValueError("report money must be integer micro-CNY")
    sign = "-" if value < 0 else ""
    whole, fraction = divmod(abs(value), 1_000_000)
    return f"{sign}{whole}.{fraction:06d}"


def _value(block: Any) -> Any:
    return block.get("value") if isinstance(block, dict) else block


def _sources(block: Any) -> str:
    if isinstance(block, list):
        refs = block
    elif isinstance(block, dict):
        if "sources" in block:
            refs = block["sources"]
        elif "source" in block:
            refs = [block["source"]]
        elif "id" in block:
            refs = [block]
        else:
            refs = []
    else:
        refs = []
    labels = set()
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        if "line_number" in ref:
            location = f"第{_text(ref['line_number'])}行"
        else:
            location = _text(ref.get("json_pointer") or "/（文档根）")
        labels.add(f"{_text(ref.get('id'))} · {location}")
    return "；".join(sorted(labels)) or "未提供来源定位"


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    # Each caller passes escaped values or formatter output; static headers are trusted.
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows),
        "",
    ]


def _quality(quality: dict) -> list[str]:
    base = quality["baseline_answer"]
    ratios = base["ratios"]
    lines = [
        "## 质量：三层指标与各自分母",
        "",
        "第一层是请求是否完成与是否返回预期结果；第二层是已交付回答的事实正确性和引用支持；"
        "第三层是检索覆盖。服务完成、引用支持、检索命中均不能单独代表回答完全正确。",
        "",
        f"第12课回答基线执行 {_num(_value(base['counts']['executed']))} 例，"
        f"blocked {_num(_value(base['counts']['blocked']))} 例。blocked 未执行，不能算通过。"
        f"来源：{_sources(base['counts']['executed'])}；{_sources(base['counts']['blocked'])}。",
        "",
    ]
    names = {
        "operational_success_rate": "运行完成率",
        "expected_outcome_rate": "预期结果匹配率",
        "reviewed_correct_rate": "复核后结果适当率（含适当拒答）",
        "full_answer_correct_rate": "完整回答子集正确率",
        "refusal_appropriate_rate": "拒答子集合适率",
        "fact_coverage_micro": "必要事实覆盖（micro）",
        "citation_set_support_micro": "已交付论断的引用集合支持（micro）",
    }
    lines += _table(
        ["回答指标", "分子", "分母", "比例", "来源 ID · JSON Pointer"],
        [
            [
                label,
                _num(ratios[key].get("numerator")),
                _num(ratios[key].get("denominator")),
                _num(ratios[key].get("value")),
                _sources(ratios[key]),
            ]
            for key, label in names.items()
            if key in ratios
        ],
    )
    lines += [
        "引用支持的分母仅包含已经交付的论断，不包含遗漏的必要事实；高引用支持不能抵消事实遗漏。",
        "",
        f"基线未完全正确案例：{len(base['failures'])} 例；保留案例标识，不复印原问题或回答。",
        "",
    ]
    lines += _table(
        ["案例 ID", "记录状态", "是否完整回答子集", "来源"],
        [
            [
                _text(row.get("case_id")),
                _text(row.get("status")),
                _text(row.get("full_answer_case")),
                _sources(row),
            ]
            for row in base["failures"]
        ],
    )
    if base.get("blocked"):
        lines += _table(
            ["blocked 案例 ID", "缺少能力", "来源"],
            [
                [
                    _text(row.get("case_id")),
                    "、".join(_text(item) for item in row.get("capabilities", [])),
                    _sources(row),
                ]
                for row in base["blocked"]
            ],
        )
    group_names = {
        "answer_baseline": "第12课 dev 回答基线的检索结果",
        "retrieval_modes": "第13课 dev：dense / keyword / hybrid",
        "rerank": "第14课 dev：冻结候选池的 rerank 对照",
        "strategy_dev": "第15课 dev：策略选择",
        "strategy_holdout": "第15课 holdout：选择后验证",
    }
    metrics = ("recall", "mrr", "source_span_recall", "fact_evidence_coverage")
    lines += [
        "### 检索结果按实验与 split 分开",
        "",
        "每格格式为宏平均值 / 有效分母 n；未记录／不适用不是 0。"
        "不同 chunk 策略下 gold chunk 会变化，应优先比较 source-span recall 与事实证据覆盖。"
        "同一案例跨 arm 重复出现，不增加独立样本数；以下表格不跨实验合并。",
        "",
        "第13～15课仅评测检索覆盖，没有新增回答生成质量评测，不能据此推断回答准确率提高。"
        "context1200 复用 baseline 候选并离线重新组装30例上下文，不是新增30次检索。"
        f"来源：{_sources([s for g in quality.get('groups', []) for s in g.get('sources', [])])}。",
        "",
    ]
    for identifier, title in group_names.items():
        rows = [r for r in quality["retrieval_rows"] if r["group"] == identifier]
        if not rows:
            continue
        lines += [f"#### {title}", ""]
        group = next((g for g in quality.get("groups", []) if g["id"] == identifier), {})
        lines += [f"run：{_text(rows[0].get('run_id'))}；来源：{_sources(group or rows[0])}。", ""]
        lines += _table(
            [
                "split / arm",
                "k",
                "执行例数",
                "Recall / n",
                "MRR / n",
                "Source-span recall / n",
                "事实证据覆盖 / n",
                "来源",
            ],
            [
                [
                    f"{_text(row['split'])} / {_text(row['arm'])}",
                    _num(_value(row["k"])),
                    _num(_value(row.get("observations"))),
                    *(
                        f"{_num(row['metrics'][m].get('value'))} / "
                        f"{_num(row['metrics'][m].get('denominator'))}"
                        for m in metrics
                    ),
                    _sources([s for m in metrics for s in row["metrics"][m].get("sources", [])]),
                ]
                for row in rows
            ],
        )
        if group.get("arm_counts"):
            lines += _table(
                ["arm", "执行", "完成", "错误", "来源"],
                [
                    [
                        _text(arm),
                        *(
                            _num(_value(counts[name]))
                            for name in ("executed", "completed", "errors")
                        ),
                        _sources([s for item in counts.values() for s in item.get("sources", [])]),
                    ]
                    for arm, counts in group["arm_counts"].items()
                ],
            )
    rerank = [r for r in quality["retrieval_rows"] if r["group"] == "rerank"]
    if rerank:

        def vector(arm: str) -> list:
            return [
                [r["metrics"][m]["value"] for m in metrics]
                for r in sorted(rerank, key=lambda r: _value(r["k"]))
                if r["arm"] == arm
            ]

        same = bool(vector("hybrid")) and vector("hybrid") == vector("hybrid_rerank")
        conclusion = "所有所列覆盖指标的增益为 0" if same else "存在指标变化，须按上表逐项解释"
        lines += [
            f"rerank 对照：{conclusion}；不据此推断其他数据集收益。"
            f"来源：{_sources([s for r in rerank for s in r['sources']])}。",
            "",
        ]
    selection, holdout = quality["selected_arm"], quality["holdout_status"]
    lines += [
        f"dev 按预先冻结的字典序规则选择 {_text(selection.get('arm'))}，平局保留 baseline；"
        f"holdout 已执行：{_text(holdout.get('executed'))}，"
        f"运行状态 {_text(holdout.get('run_state'))}，"
        f"claim 状态 {_text(holdout.get('claim_state'))}。claim started 表示一次性执行声明，"
        "不能单独证明运行完成。holdout 已被使用，不能继续称为未触碰测试集。"
        f"来源：{_sources(selection)}；{_sources(holdout)}。",
        "",
        "标注与回答复核由同一 assistant 完成（same-assistant），"
        "没有独立盲评（independent blind review）。"
        "样本是小范围虚构资料，不能外推为全知识库、生产质量或独立泛化结论。"
        f"来源：{_sources(quality.get('provenance', {}))}。",
        "",
        "### 失败历史与记录缺口",
        "",
        "query rewrite 的传输失败保留在对应实验分母：存在正向 gold 时按零覆盖计入。"
        "独立的早期失败运行保留历史记录，但不与后续完成运行池化。",
        "",
    ]
    lines += _table(
        ["类型", "案例或 run", "错误代码", "计入该质量分母", "来源"],
        [
            [
                _text(row.get("kind")),
                _text(row.get("case_id", row.get("run_id"))),
                _text(row.get("failure_code")),
                _text(row.get("included_in_quality_denominator")),
                _sources(row),
            ]
            for row in quality.get("failure_history", [])
        ],
    )
    for gap in quality.get("recording_gaps", []):
        lines += [f"- {_text(gap.get('detail'))} 来源：{_sources(gap)}。"]
    return lines + [""]


def _performance(performance: dict) -> list[str]:
    lines = [
        "## 性能：native HTTP 与 ASGI 受控窗口分开",
        "",
        "这是有界闭环 smoke 测量。闭环会因前序请求阻塞而减少后续到达，存在 coordinated omission；"
        "不能作为开放到达率容量、生产 SLO 或生产吞吐上限。吞吐按成功数 / 实测墙钟窗口计算，"
        "失败保留在总体分母；各窗口分位数不平均、不跨 transport 池化。",
        "",
    ]
    for key, title in (("native", "native HTTP"), ("control", "ASGI 受控 provider")):
        group = performance["groups"][key]
        outcomes = group["outcomes"]
        lines += [
            f"{title}：{_num(group['request_count'])} 个请求，"
            f"成功 {_num(outcomes['success'])}，非成功 "
            f"{_num(group['request_count'] - outcomes['success'])}；"
            f"来源：{_sources(group)}。",
            "",
        ]
    context = performance.get("measurement_context", {})
    native_context, control_context = context.get("native", {}), context.get("control", {})
    host = native_context.get("host")
    if host:
        lines += [
            f"native 环境：{_text(host.get('platform'))} {_text(host.get('release'))}，"
            f"逻辑 CPU {_num(host.get('logical_processors'))}，Python {_text(host.get('python'))}。"
            f"来源：{_sources(native_context)}。",
            "",
        ]
    memory = native_context.get("memory_observation")
    if memory:
        lines += [
            f"native preflight 时点内存快照：空闲 {_num(memory.get('free_memory_kib'))} KiB，"
            f"总计 {_num(memory.get('total_memory_kib'))} KiB。仅适用于预检时点，"
            "不能作为受控窗口内存或持续资源使用量。"
            f"来源：{_sources(native_context)}。",
            "",
        ]
    environment = control_context.get("environment_snapshot")
    if environment:
        cpu_labels = [
            f"{_text(cpu.get('Name'))}，物理核 {_num(cpu.get('NumberOfCores'))}，"
            f"逻辑 CPU {_num(cpu.get('NumberOfLogicalProcessors'))}"
            for cpu in environment.get("cpu", [])
        ]
        lines += [
            f"受控环境快照：{_text(environment.get('captured_at'))}；"
            + "；".join(cpu_labels)
            + f"。主机进程 {_num(environment.get('all_process_count'))}，"
            f"DocMind 相关进程 {_num(environment.get('docmind_process_count'))}；"
            "进程数量不能推断 CPU 利用率，受控窗口没有对应内存观测。"
            f"来源：{_sources(control_context)}。",
            "",
        ]
    if control_context.get("profile_order"):
        lines += [
            "受控 profile 执行顺序："
            + " → ".join(_text(item) for item in control_context["profile_order"])
            + f"。来源：{_sources(control_context)}。",
            "",
        ]
    lines += [
        "### native 热缓存、冷 SSE 与冷并发",
        "",
        "热命中新增模型请求为 0 时，其时延代表缓存路径。冷并发使用不同 principal，"
        "与同一 principal 的受控窗口条件不同。SSE 时间点为客户端观察到的事件，"
        "first draft 是尚未核验的草稿，不是模型供应商 token TTFT；"
        "final 才是完成核验的正式结果，total 包含完整响应生命周期。",
        "",
        "prime 使用 cache_mode=use，包含 miss 后生成并 store；冷请求使用 bypass。"
        "热命中处于 TTL=300秒窗口内，热批次包含每0.1秒续租保护的开销，不能视为模型生成耗时。"
        "prime 与 cold_sse 各仅1例，不能凭这两个观测宣称 SSE 更快。"
        f"来源：{_sources(performance['groups']['native'])}。",
        "",
    ]
    native_rows = []
    for row in performance["native_windows"]:
        all_times = row["latency_seconds"]["all_completed"]
        success_total = row["latency_seconds"]["success_only"]["total_seconds"]
        native_rows.append(
            [
                _text(row["phase"]),
                _text(row.get("cache_mode")),
                _num(row["concurrency"]),
                _num(row["principal_count"]),
                _num(row["request_count"]),
                _num(row["outcomes"]["success"]),
                _num(row.get("new_model_requests")),
                *(
                    _num(all_times[t]["p50"])
                    for t in (
                        "headers_seconds",
                        "first_event_seconds",
                        "first_draft_seconds",
                        "final_seconds",
                    )
                ),
                _num(all_times["total_seconds"]["p95"]),
                f"{_num(success_total['p95'])} / {_num(success_total['n'])}",
                _num(row["window_seconds"]),
                _num(row["success_throughput_per_second"]),
                _sources(row),
            ]
        )
    lines += _table(
        [
            "阶段",
            "cache mode",
            "并发",
            "principal 数",
            "总 n",
            "成功 n",
            "新增模型请求",
            "headers p50 秒",
            "首事件 p50 秒",
            "首 draft p50 秒",
            "final p50 秒",
            "全请求 total p95 秒",
            "成功 total p95 秒 / n",
            "窗口秒",
            "成功请求/秒",
            "来源",
        ],
        native_rows,
    )
    lines += [
        "### ASGI 进程内受控窗口",
        "",
        "ASGI 使用同事件循环且响应缓冲；headers、首事件、draft、final 时间点均不支持，"
        "记为 null，不是 0，也不报告 TTFT。这里的 total 不能当作 native 网络或真实模型端到端时延。",
        "",
        "受控实验运行于共享 Windows 主机，profile 按顺序执行，没有随机交叉或稳定重复测量；"
        "主机竞争与执行顺序均可能影响观测，比值不能作为 production 容量变化的因果证明。"
        f"来源：{_sources(performance.get('measurement_context', {}))}。",
        "",
    ]
    control_rows = []
    for row in performance["control_windows"]:
        outcome = row["outcomes"]
        all_total = row["latency_seconds"]["all_completed"]["total_seconds"]
        success = row["latency_seconds"]["success_only"]["total_seconds"]
        control_rows.append(
            [
                _text(row["profile"]),
                _text(row["case"]),
                _num(row["concurrency"]),
                _num(row["request_count"]),
                *(
                    _num(outcome.get(k))
                    for k in (
                        "success",
                        "rejected",
                        "business_error",
                        "protocol_error",
                        "transport_error",
                        "timeout",
                    )
                ),
                _num(all_total["p95"]),
                f"{_num(success['p95'])} / {_num(success['n'])}",
                _num(row["window_seconds"]),
                _num(row["success_throughput_per_second"]),
                _sources(row),
            ]
        )
    lines += _table(
        [
            "profile",
            "工况",
            "并发",
            "总 n",
            "成功",
            "拒绝",
            "业务错误",
            "协议错误",
            "传输错误",
            "超时",
            "全请求 total p95 秒",
            "成功 total p95 秒 / n",
            "窗口秒",
            "成功请求/秒",
            "来源",
        ],
        control_rows,
    )
    summary = performance.get("control_summary", {})
    lines += [
        f"预热 {_num(summary.get('excluded_warmup_requests'))} 请求排除于测量窗口；"
        f"来源：{_sources(summary.get('warmup_sources', []))}。",
        "",
        "分位数使用 nearest-rank。小窗口 p95 可能等于样本最大值，p99 样本稀疏；"
        "成功 p95 的 n 单独列示，无成功观测时保留未记录／不适用。",
        "",
        "### 单轴对照与失败保留",
        "",
        "仅将 principal 模型容量从 1 改为 2，其他计划与请求序列保持一致；"
        "比值只是所测窗口观察，不能升级为生产容量的因果结论。",
        "",
    ]
    lines += _table(
        [
            "并发",
            "前成功 / 拒绝",
            "后成功 / 拒绝",
            "前成功请求/秒",
            "后成功请求/秒",
            "观察比值",
            "前成功 p95 秒",
            "后成功 p95 秒",
            "来源",
        ],
        [
            [
                _num(r["concurrency"]),
                f"{r['baseline_success']} / {r['baseline_rejected']}",
                f"{r['comparison_success']} / {r['comparison_rejected']}",
                _num(r["baseline_goodput"]),
                _num(r["comparison_goodput"]),
                _num(r["observed_goodput_ratio"]),
                _num(r["baseline_p95_success"]),
                _num(r["comparison_p95_success"]),
                _sources(r),
            ]
            for r in performance.get("control_comparisons", [])
        ],
    )
    lines += _table(
        ["失败历史 / 工况", "组", "并发", "来源"],
        [
            [
                _text(r.get("case", r.get("kind"))),
                _text(r.get("group")),
                _num(r.get("concurrency")),
                _sources(r),
            ]
            for r in performance.get("failures", [])
        ],
    )
    lines += [
        "两个 singleflight 窗口均超时，不能称为成功交付或达到时延验收。"
        "历史 http_503 仍保留为 business_error，缺失响应体不能推断为 retrieval_busy。"
        f"来源：{_sources(performance.get('control_error_code_sources', []))}。",
        "",
    ]
    diagnostic = performance.get("diagnostic")
    if diagnostic:
        lines += [
            f"单请求诊断记录 SQL 调用 {_num(diagnostic.get('sql_calls'))} 次、"
            f"累计 SQL {_num(diagnostic.get('sql_seconds'))} 秒。累计操作计时可重叠，"
            f"不能相加为端到端时间，也不是容量证据。来源：{_sources(diagnostic)}。",
            "",
        ]
    return lines


def _costs(costs: dict) -> list[str]:
    main, history = costs["main"], costs["history_subset"]
    lines = [
        "## 成本：主账本与历史调用子集分开",
        "",
        f"主 PostgreSQL 账本截至 {_text(main.get('as_of'))}，共 {_num(main.get('row_count'))} 行。"
        f"来源：{_sources(main)}。",
        "",
        "所有金额从整数 micro-CNY 精确换算为人民币元，保留六位小数。"
        "succeeded 是按所配置单价计算的估算费用，不是供应商实扣；uncertain 表示结果或费用不确定；"
        "reserved 是预算预留，不能算已消费。reported tokens 未知保持未知，不补 0。",
        "",
    ]
    headers = ["状态", "调用行数", "金额（CNY）", "reported tokens 未知行数"]

    def status_rows(rows: list[dict]) -> list[list[str]]:
        return [
            [
                _text(r.get("status")),
                _num(r.get("count")),
                _money(r.get("amount_micro_cny")),
                _num(r.get("reported_tokens_unknown_count")),
            ]
            for r in rows
        ]

    lines += _table(headers, status_rows(main.get("by_status", [])))
    lines += ["### 主账本按月份、模型、操作、状态分组", ""]
    lines += _table(
        ["预算月", "模型", "操作", *headers, "预留 tokens", "已知 reported tokens 合计"],
        [
            [
                _text(r.get("budget_month")),
                _text(r.get("model")),
                _text(r.get("operation")),
                *status_rows([r])[0],
                _num(r.get("reserved_tokens_sum")),
                _num(r.get("reported_tokens_known_sum")),
            ]
            for r in main.get("groups", [])
        ],
    )
    lines += [
        "### 第21–28课历史新增调用子集",
        "",
        f"选取 {_num(history.get('count'))} 条记录，去重 {_num(history.get('unique_count'))} 条；"
        f"范围：{_text(history.get('scope'))}。这不是该时期全部调用，也不与主账本金额相加，"
        f"避免重复与跨范围计费。来源：{_sources(history)}。",
        "",
    ]
    lines += _table(headers, status_rows(history.get("by_status", [])))
    for note in costs.get("accounting_notes", []):
        lines += [f"- {_text(note)}"]
    return lines + [""]


def _engineering(engineering: dict) -> list[str]:
    fault, business = engineering.get("fault", {}), engineering.get("business", {})
    recovery, ci = engineering.get("recovery", {}), engineering.get("ci", {})
    phases = fault.get("phases", [])
    phase_label = (
        "、".join(_text(item) for item in phases) if isinstance(phases, list) else _text(phases)
    )
    lines = [
        "## 工程验证：安全、恢复与业务版本演示",
        "",
        "本节说明受测工程能力，不能计入性能请求样本，也不能等同于全系统安全认证或生产恢复承诺。",
        "",
        f"故障与隔离验证：场景 {_num(fault.get('scenarios'))}；阶段 {phase_label}；"
        f"样例文件 {_num(fault.get('sample_files'))}。来源：{_sources(fault)}。",
        "",
        "受限 native 业务版本演示：同一问题的首次响应 SLA 从 "
        f"v1 {_num(business.get('v1_sla_working_hours'))} 工作小时变为 "
        f"v2 {_num(business.get('v2_sla_working_hours'))} 工作小时，结合引用与原件核对版本变化。"
        f"测量类别：{_text(business.get('measurement_kind'))}。"
        "这是制度规定的首次响应时限，不是执行耗时，也不能据此证明效率提升。"
        f"来源：{_sources(business)}。",
        "",
        f"恢复演练产物 {_num(recovery.get('artifact_count'))} 个；"
        f"缓存策略：{_text(recovery.get('cache_policy'))}。来源：{_sources(recovery)}。",
        "",
    ]
    authorization = engineering.get("authorization")
    if authorization:
        lines += [
            "早期质量评测中的授权负例因当时能力限制而 blocked；"
            "该历史状态不代表当前平台没有 RBAC。后续第17／27课的 native 权限验证单独列证，"
            "不将旧质量样本补记为 passed，也不改变原质量分母。"
            f"来源：{_sources(authorization)}。",
            "",
        ]
    checks = recovery.get("checks", [])
    if checks:
        lines += ["已记录的恢复核对项：" + "、".join(_text(c) for c in checks) + "。", ""]
    lines += [
        f"CI 本地选定测试节点通过 {_num(ci.get('node_passed'))} 项；"
        f"托管 CI 已验证：{_text(ci.get('hosted_validated'))}。"
        f"本地检查不替代托管环境执行记录。来源：{_sources(ci)}。",
        "",
    ]
    for boundary in engineering.get("boundaries", []):
        lines += [f"- {_text(boundary)}"]
    return lines + [""]


def render_report(facts: dict) -> str:
    """Return human-readable Markdown, using only supplied, verified aggregate facts."""
    if facts.get("schema_version", facts.get("schema")) != 1:
        raise ValueError("unsupported report schema")
    as_of = facts["report_as_of"]
    if not isinstance(as_of, str) or date.fromisoformat(as_of).isoformat() != as_of:
        raise ValueError("report_as_of must be an explicit ISO date")
    quality, performance = facts["quality"], facts["performance"]
    reviewed = quality["baseline_answer"]["ratios"].get("reviewed_correct_rate", {})
    full_answer = quality["baseline_answer"]["ratios"].get("full_answer_correct_rate", {})
    refusal = quality["baseline_answer"]["ratios"].get("refusal_appropriate_rate", {})
    lines = [
        "# DocMind 质量、性能与成本报告",
        "",
        f"报告日期：{_text(as_of)}；应用版本：{_text(facts.get('app_version'))}；事实 schema：1。",
        "",
        f"现有证据支持：回答基线经复核结果适当 {_num(reviewed.get('numerator'))} / "
        f"{_num(reviewed.get('denominator'))}，其中完整回答正确 "
        f"{_num(full_answer.get('numerator'))} / {_num(full_answer.get('denominator'))}、"
        f"拒答适当 {_num(refusal.get('numerator'))} / {_num(refusal.get('denominator'))}；"
        "检索对照、native HTTP 与 ASGI 测量、费用账本及"
        "恢复演练均有可定位记录。它们支撑当前受测范围的工程复盘，尚不足以证明企业级生产就绪。"
        f"来源：{_sources(reviewed)}；{_sources(full_answer)}；{_sources(refusal)}。",
        "",
        "本报告只离线汇总既有证据，不重新调用模型、不运行负载或业务服务。"
        "企业级知识库与 RAG 平台仍是建设目标。各节明确样本、分母、环境、失败与未完成能力；"
        "来源标签为证据 ID 与原始文件 JSON Pointer（文本证据使用行号），"
        "末尾列出相对路径及 SHA-256。"
        "哈希证明内容一致性，不单独证明来源真实性、实验成功或当前部署状态。",
        "",
    ]
    lines += _quality(quality)
    lines += _performance(performance)
    lines += _costs(facts["costs"])
    lines += _engineering(facts["engineering"])
    lines += [
        "## 已知不足与下一步验收",
        "",
        "下表是尚待落实的改进计划；验收条件是后续受控验证目标，不能视为修复已经完成。",
        "",
    ]
    lines += _table(
        ["优先级", "已知问题", "下一步", "验收条件", "依据证据 ID"],
        [
            [
                _text(r.get("priority")),
                _text(r.get("problem")),
                _text(r.get("next_step")),
                _text(r.get("acceptance")),
                "；".join(_text(identifier) for identifier in r.get("evidence_ids", [])),
            ]
            for r in facts.get("improvements", [])
        ],
    )
    lines += [
        "## Manifest 证据索引",
        "",
        "仅列元数据，不复制原 query、逐行账本或私有 payload。",
        "",
    ]
    lines += _table(
        ["证据 ID", "仓库相对路径", "SHA-256"],
        [
            [_text(r.get("id")), _text(r.get("repo_relative_path")), _text(r.get("sha256"))]
            for r in sorted(facts.get("evidence", []), key=lambda r: str(r.get("id", "")))
        ],
    )
    return "\n".join(lines).rstrip() + "\n"
