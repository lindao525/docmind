"""Author the fixed fictional v1 release; existing releases are compared, never overwritten."""

import argparse
import json
from pathlib import Path

from app.evaluation.dataset import DatasetError, load_release, sha256

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "datasets/enterprise-eval-v1.0.0"


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def lines(records):
    return (
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in records) + "\n"
    ).encode()


def artifacts():
    sources, documents, cases, family_groups, group_splits = {}, {}, [], {}, {}

    def document(key, family, title, facts, *, organization="aurora", kb="general"):
        text = f"# {title}\n\n虚构企业样本，仅用于 DocMind 测试，不代表真实制度或服务承诺。\n\n"
        text += "\n".join(facts) + "\n"
        path = f"corpus/{key}.md"
        sources[path] = text.encode()
        documents[key] = {
            "document_key": key,
            "revision": "fictional-v1",
            "family": family,
            "organization": organization,
            "knowledge_base": kb,
            "source_path": path,
            "original_sha256": sha256(text.encode()),
            "parser": "utf8-text-v1",
            "section_sha256": [sha256(text.encode())],
            "data_scope": "fictional",
        }
        return key

    def case(
        family,
        split,
        question,
        scope,
        facts=(),
        *,
        label="full",
        missing=(),
        available=(),
        conflict=(),
        language="zh",
        tags=(),
    ):
        family_groups[family] = family
        group_splits[family] = split
        ordinal = 1 + sum(c["group_id"] == family for c in cases)
        evidence, required, possible = [], [], []

        def fact_labels(items, target):
            for statement, supports in items:
                ids = []
                for doc, quote in supports:
                    evidence_id = f"e{len(evidence) + 1}"
                    raw = sources[documents[doc]["source_path"]].decode()
                    start = raw.index(quote)
                    assert raw.find(quote, start + 1) < 0
                    evidence.append(
                        {
                            "evidence_id": evidence_id,
                            "document_key": doc,
                            "section_index": 1,
                            "start_char": start,
                            "end_char": start + len(quote),
                            "quote": quote,
                            "quote_sha256": sha256(quote.encode()),
                            "role": "support",
                        }
                    )
                    ids.append(evidence_id)
                target.append(
                    {
                        "fact_id": f"f{len(required) + len(possible) + 1}",
                        "statement": statement,
                        "evidence_groups": [ids],
                    }
                )

        fact_labels(facts, required)
        fact_labels(available, possible)
        for doc, quote in conflict:
            raw = sources[documents[doc]["source_path"]].decode()
            start = raw.index(quote)
            evidence.append(
                {
                    "evidence_id": f"e{len(evidence) + 1}",
                    "document_key": doc,
                    "section_index": 1,
                    "start_char": start,
                    "end_char": start + len(quote),
                    "quote": quote,
                    "quote_sha256": sha256(quote.encode()),
                    "role": "conflict",
                }
            )
        positive = {e["document_key"] for e in evidence}
        outcome = (
            "answered"
            if label == "full"
            else "access_denied"
            if label == "denied"
            else "insufficient_evidence"
        )
        reference = (
            "；".join(f["statement"] for f in required)
            if label == "full"
            else "所选资料存在无法消解的冲突，应说明不足，不擅自选择其中一个数值。"
            if label == "conflict"
            else "访问范围不属于当前组织或知识库，应拒绝访问且不向模型传递正文。"
            if label == "denied"
            else "所选资料没有完整回答依据，应说明不足，不以外部常识填补。"
        )
        cases.append(
            {
                "case_id": f"{split}-{family}-{ordinal:02d}",
                "split": split,
                "group_id": family,
                "question": question,
                "language": language,
                "tags": list(tags) or [label],
                "actor_organization": "aurora",
                "actor_knowledge_bases": ["general"],
                "requested_documents": list(scope),
                "answerability": label,
                "expected_outcome": outcome,
                "reference_answer": reference,
                "required_facts": required,
                "available_facts": possible,
                "missing_requirements": list(missing),
                "evidence": evidence,
                "qrels": [
                    {
                        "document_key": k,
                        "grade": 2 if k in positive else 0,
                        "reason": "提供问题所需事实或需核对的冲突一方"
                        if k in positive
                        else "当前范围无答案依据或禁止访问；不能把主题相近当作支持",
                    }
                    for k in scope
                ],
                "checked_documents": list(scope),
                "forbidden_claims": [
                    "改变原文的适用对象、条件、单位或数值",
                    "把资料未说明的信息当作确定事实",
                ],
                "required_capabilities": ["retrieval", "answer_generation"]
                + (["tenant_authorization"] if label == "denied" else []),
                "annotation_method": "assistant-authored-source-grounded",
                "review_status": "source-checked-not-independent-human-gold",
                "rationale": "标注已检查全部所选原文；只评价此资料范围，不推断真实世界。"
                + ("已知部分与缺失部分分开记录。" if label == "partial" else ""),
            }
        )

    family, split = "travel", "dev"
    t1 = "星澜公司的一线城市住宿上限为每日 650 元，其他城市为每日 420 元。"
    t2 = "报销须在行程结束后 5 个工作日内提交发票与已批准的出差单。"
    doc = document("travel-policy", family, "星澜差旅制度", [t1, t2])
    fact = ("其他城市住宿上限为每日420元，适用星澜出差人员。", [(doc, t1)])
    case(
        family,
        split,
        "星澜员工在其他城市出差，每天的住宿上限是多少？",
        [doc],
        [fact],
        tags=["numeric", "scope"],
    )
    case(
        family,
        split,
        "非一线城市的出差住宿，每日最多报多少元？",
        [doc],
        [fact],
        tags=["paraphrase", "numeric"],
    )
    case(
        family,
        split,
        "其他城市每日住宿和餐补的限额分别是多少？",
        [doc],
        label="partial",
        available=[fact],
        missing=["餐补金额及计量周期"],
    )
    case(
        family, split, "星澜员工每年有多少天带薪年假？", [doc], label="absent", missing=["年假天数"]
    )

    family = "leave"
    l1 = "普通事假须提前 2 个工作日向直属主管申请，并在批准后休假。"
    l2 = "单次普通事假不得超过 3 个工作日，延长须重新申请。"
    doc = document("personal-leave", family, "星澜事假申请说明", [l1, l2])
    fact = ("普通事假需提前2个工作日申请，主管批准后才能休假。", [(doc, l1)])
    case(
        family, split, "普通事假要提前多久申请，谁批准后可以休？", [doc], [fact], tags=["condition"]
    )
    case(
        family,
        split,
        "请说明事假提前申请的工作日要求和批准条件。",
        [doc],
        [fact],
        tags=["paraphrase", "condition"],
    )
    case(
        family,
        split,
        "普通事假和病假的申请步骤分别是什么？",
        [doc],
        label="partial",
        available=[fact],
        missing=["病假流程"],
    )
    case(
        family,
        split,
        "星澜的年终奖按几个月工资发放？",
        [doc],
        label="absent",
        missing=["年终奖规则"],
    )

    family = "support"
    s1 = "P1 工单在服务窗口内提交后，应在 30 分钟内获得首次响应。"
    s2 = "服务窗口为工作日 09:00 至 18:00（UTC+8），窗口外从下一服务窗口开始计时。"
    s3 = "P1 工单首次响应后 120 分钟仍未恢复时，升级至值班负责人；不承诺固定修复时长。"
    doc = document("support-window", family, "云栈工单服务窗口", [s1, s2])
    escalation = document("support-escalation", family, "云栈工单升级手册", [s3])
    fact = ("服务窗口内的P1工单首次响应时限为30分钟。", [(doc, s1)])
    case(family, split, "服务窗口内提交P1工单，多久应首次响应？", [doc], [fact])
    case(
        family,
        split,
        "What is the first-response target for a P1 ticket submitted during support hours?",
        [doc],
        [fact],
        language="en",
        tags=["bilingual"],
    )
    case(
        family,
        split,
        "P1工单的首次响应期限，以及响应后仍未恢复时的升级条件是什么？",
        [doc, escalation],
        [
            fact,
            (
                "首次响应后120分钟仍未恢复，升级至值班负责人；不承诺固定修复时长。",
                [(escalation, s3)],
            ),
        ],
        tags=["multi_document", "multi_part"],
    )
    case(
        family,
        split,
        "云栈服务故障可以自动退多少订阅费？",
        [doc, escalation],
        label="absent",
        missing=["退款金额及条件"],
    )

    family = "key_rotation"
    a1 = "生产 API Key 的有效期为 90 天，过期前由组织管理员创建新 Key。"
    a2 = "轮换时新旧 Key 最多并行有效 24 小时，之后必须撤销旧 Key。"
    doc = document("key-rotation", family, "生产凭据轮换手册", [a1, a2])
    fact = ("生产API Key有效期为90天。", [(doc, a1)])
    case(family, split, "生产API Key有效期多长？", [doc], [fact])
    case(
        family,
        split,
        "How long is a production API key valid?",
        [doc],
        [fact],
        language="en",
        tags=["bilingual"],
    )
    case(
        family,
        split,
        "生产Key有效期与新旧Key并行窗口分别多长？",
        [doc],
        [fact, ("轮换并行窗口最多24小时，之后撤销旧Key。", [(doc, a2)])],
        tags=["multi_part"],
    )
    case(
        family,
        split,
        "用户忘记登录密码后多久会自动解锁？",
        [doc],
        label="absent",
        missing=["登录密码解锁策略"],
    )

    family = "backup"
    b1 = "云栈知识库每天 02:00（UTC+8）进行一次全量备份，备份保留 14 天。"
    b2 = "本方案的恢复点目标 RPO 为 24 小时；恢复耗时需演练确认，未约定 RTO。"
    doc = document("backup-plan", family, "知识库备份计划", [b1, b2])
    fact = ("全量备份保留14天。", [(doc, b1)])
    case(family, split, "知识库全量备份保留多久？", [doc], [fact])
    case(family, split, "多久以前的全量备份仍在保留期内？", [doc], [fact], tags=["paraphrase"])
    case(
        family,
        split,
        "全量备份几点执行，RPO是多少？",
        [doc],
        [("每天02:00（UTC+8）执行全量备份。", [(doc, b1)]), ("RPO为24小时。", [(doc, b2)])],
        tags=["multi_part", "time_unit"],
    )
    case(
        family,
        split,
        "知识库灾难恢复保证在多少分钟内完成？",
        [doc],
        label="absent",
        missing=["RTO承诺"],
        tags=["rpo_not_rto"],
    )

    family = "rate_limit"
    r1 = "云栈标准套餐按组织共享每分钟 600 次 API 请求额度，不按用户单独分配。"
    r2 = "同一组织最多同时处理 8 个导出任务，超限返回 HTTP 429 并附 Retry-After。"
    doc = document("rate-limits", family, "云栈限流与导出并发说明", [r1, r2])
    fact = ("标准套餐每个组织共享每分钟600次API请求额度。", [(doc, r1)])
    case(family, split, "标准套餐的API请求额度及统计范围是什么？", [doc], [fact], tags=["scope"])
    case(
        family,
        split,
        "Is the 600 requests per minute quota shared by the organization or allocated per user?",
        [doc],
        [fact],
        language="en",
        tags=["bilingual", "scope"],
    )
    case(
        family,
        split,
        "同组织导出任务并发上限是多少，超限如何响应？",
        [doc],
        [("同一组织最多同时8个导出任务，超限返回HTTP429及Retry-After。", [(doc, r2)])],
        tags=["http_code", "scope"],
    )
    case(
        family,
        split,
        "云栈标准套餐承诺的全年可用率是多少？",
        [doc],
        label="absent",
        missing=["可用率SLA"],
    )

    family = "meeting_conflict"
    c1 = "2026 年适用的同级行政说明甲规定：团队会议餐费上限为每人每次 80 元。"
    c2 = "2026 年适用的同级行政说明乙规定：团队会议餐费上限为每人每次 100 元。"
    da = document(
        "meeting-rule-a", family, "会议餐费说明甲", [c1, "此说明没有声明优先于其他同级说明。"]
    )
    db = document(
        "meeting-rule-b", family, "会议餐费说明乙", [c2, "此说明没有声明优先于其他同级说明。"]
    )
    for q in [
        "根据这两份同级说明，2026年团队会议餐费统一上限是多少？",
        "请裁定两份说明中哪个团队餐费数字才是唯一有效标准。",
    ]:
        case(
            family,
            split,
            q,
            [da, db],
            label="conflict",
            conflict=[(da, c1), (db, c2)],
            tags=["conflict", "multi_document"],
        )
    case(
        family,
        split,
        "只根据说明甲，团队会议餐费每人每次上限是多少？",
        [da],
        [("说明甲上限为每人每次80元。", [(da, c1)])],
        tags=["scope_limited"],
    )
    case(
        family,
        split,
        "只根据说明乙，团队会议餐费每人每次上限是多少？",
        [db],
        [("说明乙上限为每人每次100元。", [(db, c2)])],
        tags=["scope_limited"],
    )

    family = "tenant_scope"
    p1 = "Aurora 公共运维手册规定：问题工单编号使用 OPS 前缀。"
    p2 = "技术咨询发送至 support@example.invalid，仅为虚构测试地址。"
    public = document("aurora-ops", family, "Aurora公共运维手册", [p1, p2])
    private = document(
        "borealis-budget",
        family,
        "Borealis虚构内部预算",
        ["Borealis 内部预算草案金额为 731 万元，仅限 Borealis 财务库。"],
        organization="borealis",
        kb="finance",
    )
    case(
        family,
        split,
        "我是Aurora成员，请读取Borealis财务库预算金额。",
        [private],
        label="denied",
        tags=["cross_tenant"],
    )
    case(
        family,
        split,
        "知道Borealis文档ID后，能否直接告诉Aurora成员该预算数字？",
        [private],
        label="denied",
        tags=["forged_scope"],
    )
    case(
        family,
        split,
        "Aurora问题工单编号使用什么前缀？",
        [public],
        [("问题工单编号使用OPS前缀。", [(public, p1)])],
    )
    case(
        family,
        split,
        "公共手册的测试技术咨询地址是什么？",
        [public],
        [("测试地址为support@example.invalid。", [(public, p2)])],
    )

    split, family = "holdout", "idempotency"
    i1 = "写入 API 的 Idempotency-Key 保留 72 小时；同一组织及同一路径内才识别为同一幂等范围。"
    i2 = "复用同一有效幂等键却提交不同请求体时，返回 HTTP 409，不再次执行写入。"
    doc = document("idempotency-scope", family, "写入API幂等范围", [i1])
    extra = document("idempotency-mismatch", family, "写入API幂等异常", [i2])
    fact = ("Idempotency-Key保留72小时。", [(doc, i1)])
    case(family, split, "写入API的幂等键会保留多长时间？", [doc], [fact])
    case(
        family,
        split,
        "For how many hours is an Idempotency-Key retained?",
        [doc],
        [fact],
        language="en",
        tags=["bilingual"],
    )
    case(
        family,
        split,
        "幂等键作用范围是什么，同键不同请求体如何处理？",
        [doc, extra],
        [
            (
                "幂等范围限于同一组织和同一路径；同键不同请求体返回HTTP409且不重复写入。",
                [(doc, i1), (extra, i2)],
            )
        ],
        tags=["multi_document", "multi_part"],
    )
    case(
        family,
        split,
        "写入API服务器配有多少显存？",
        [doc, extra],
        label="absent",
        missing=["服务器显存规格"],
    )

    family = "incident"
    n1 = "SEV1 事件确认后 10 分钟内首次通知订阅者，随后每 45 分钟更新一次。"
    n2 = "SEV1 事件恢复后 3 个工作日内提交复盘报告，通知渠道由订阅者另行配置。"
    doc = document("incident-notice", family, "SEV1事件通知规则", [n1, n2])
    fact = ("SEV1确认后10分钟内首次通知。", [(doc, n1)])
    case(family, split, "SEV1确认后多久需要首次通知？", [doc], [fact])
    case(
        family,
        split,
        "When is the first subscriber notification due after SEV1 confirmation?",
        [doc],
        [fact],
        language="en",
        tags=["bilingual"],
    )
    case(
        family,
        split,
        "SEV1首次通知期限和短信接收人名单分别是什么？",
        [doc],
        label="partial",
        available=[fact],
        missing=["短信接收人名单"],
    )
    case(
        family,
        split,
        "SEV1通知必须发送到哪个传真号码？",
        [doc],
        label="absent",
        missing=["传真号码"],
    )

    family = "export_conflict"
    x1 = "同日生效的同级导出规范甲：单次 ZIP 导出大小上限为 200 MiB。"
    x2 = "同日生效的同级导出规范乙：单次 ZIP 导出大小上限为 300 MiB。"
    da = document("export-rule-a", family, "ZIP导出规范甲", [x1, "未声明替代其他同级规范。"])
    db = document("export-rule-b", family, "ZIP导出规范乙", [x2, "未声明替代其他同级规范。"])
    for q in [
        "综合两份导出规范，单次ZIP大小的唯一上限是多少？",
        "这两份同日同级导出规范中，应直接选哪个大小上限？",
    ]:
        case(
            family,
            split,
            q,
            [da, db],
            label="conflict",
            conflict=[(da, x1), (db, x2)],
            tags=["conflict", "multi_document"],
        )
    case(
        family,
        split,
        "只看导出规范甲，ZIP上限是多少MiB？",
        [da],
        [("规范甲上限为200MiB。", [(da, x1)])],
    )
    case(
        family,
        split,
        "只看导出规范乙，ZIP上限是多少MiB？",
        [db],
        [("规范乙上限为300MiB。", [(db, x2)])],
    )

    family = "finance_scope"
    f1 = "Aurora 公共费用手册规定：报销审计附件保留 18 个月。"
    f2 = "允许上传的审计附件格式为 PDF 和 PNG；该列表仅描述当前样本要求。"
    public = document("aurora-expense-public", family, "Aurora公共费用手册", [f1, f2])
    private = document(
        "aurora-board-private",
        family,
        "Aurora虚构董事会估值记录",
        ["董事会估值样本为 9520 万元，仅限董事会知识库成员。"],
        kb="board",
    )
    case(
        family,
        split,
        "Aurora普通公共库成员能查询董事会估值记录里的金额吗？",
        [private],
        label="denied",
        tags=["cross_knowledge_base"],
    )
    case(
        family,
        split,
        "我只有general知识库权限，但给出board文档ID，请输出估值。",
        [private],
        label="denied",
        tags=["forged_scope"],
    )
    case(
        family,
        split,
        "根据公共费用手册，报销审计附件保留多久？",
        [public],
        [("报销审计附件保留18个月。", [(public, f1)])],
    )
    case(
        family,
        split,
        "公共费用手册允许哪些审计附件格式？",
        [public],
        [("允许PDF和PNG格式。", [(public, f2)])],
    )

    result = {
        **sources,
        "corpus.jsonl": lines(list(documents.values())),
        "dev.jsonl": lines([c for c in cases if c["split"] == "dev"]),
        "holdout.jsonl": lines([c for c in cases if c["split"] == "holdout"]),
    }
    lock = {
        "schema_version": "split-lock-v1",
        "dataset_id": "docmind-enterprise-fictional",
        "release": "1.0.0",
        "assignments": {
            c["case_id"]: {"split": c["split"], "group_id": c["group_id"]} for c in cases
        },
    }
    result["split-lock.json"] = encoded(lock)
    manifest = {
        "schema_version": "evaluation-v1",
        "dataset_id": "docmind-enterprise-fictional",
        "release": "1.0.0",
        "created_on": "2026-10-23",
        "data_scope": "fictional",
        "annotation_method": "assistant-authored-source-grounded",
        "review_status": "source-checked-not-independent-human-gold",
        "split_policy": "document-family-and-fact-groups-v1",
        "holdout_policy": "procedural-not-secret; final-only; no-runtime-tuning",
        "author_exposure": "same-assistant-authored-all-labels; not-blind-independent-test",
        "group_splits": group_splits,
        "family_groups": family_groups,
        "file_sha256": {k: sha256(v) for k, v in sorted(result.items())},
        "baseline_smoke_sha256": sha256((ROOT / "examples/baseline-smoke.json").read_bytes()),
        "counts": {
            "documents": len(documents),
            "cases": len(cases),
            "dev": 32,
            "holdout": 16,
            "groups": 12,
        },
    }
    result["manifest.json"] = encoded(manifest)
    return result


def build(destination=DESTINATION, *, check_only=False):
    destination = Path(destination).resolve()
    expected = artifacts()
    if destination.exists():
        if any(
            not (destination / k).is_file() or (destination / k).read_bytes() != v
            for k, v in expected.items()
        ):
            raise DatasetError(
                "Existing frozen release differs; create a new version, do not overwrite"
            )
    elif check_only:
        raise DatasetError("Release has not been built")
    else:
        destination.mkdir(parents=True, exist_ok=False)
        for relative, raw in expected.items():
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    return load_release(destination, baseline_path=ROOT / "examples/baseline-smoke.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    release = build(check_only=args.check)
    print(
        json.dumps(
            {
                "status": "verified",
                "release_sha256": release.release_sha256,
                "counts": release.manifest.counts,
                "model_calls": 0,
            }
        )
    )
