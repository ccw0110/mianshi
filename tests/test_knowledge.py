from pathlib import Path
from contextlib import contextmanager
import json
import threading
import time
from uuid import uuid4

from interview_assistant.knowledge import (
    KnowledgeBase,
    extract_text,
    split_project_query_facets,
    split_text,
)


@contextmanager
def temporary_index(label: str):
    # The Windows CI account can retain an inaccessible pytest tmp directory
    # after an interrupted run, so these tests use unique workspace-local files.
    path = Path(f".test-{label}-{uuid4().hex}.json")
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)
        for temporary_path in path.parent.glob(f"{path.name}.*.tmp"):
            temporary_path.unlink(missing_ok=True)


def test_split_text_uses_overlap_and_keeps_all_content() -> None:
    text = "甲" * 800 + "。" + "乙" * 800
    chunks = split_text(text, chunk_size=900, overlap=150)
    assert len(chunks) >= 2
    assert chunks[0].endswith("。")
    assert "。" in chunks[1][:160]
    assert "乙" in chunks[1]


def test_chinese_bm25_retrieval() -> None:
    path = Path(".test-index.json")
    try:
        kb = KnowledgeBase(path)
        count = kb.replace_documents(
            [
                ("resume.txt", "负责电商订单系统，将接口延迟降低百分之四十，使用 Redis 和消息队列。"),
                ("notes.txt", "擅长跨团队项目管理和需求沟通。"),
            ]
        )
        results = kb.search("你怎么优化订单接口性能？", top_k=1)
        assert count == 2
        assert results[0].chunk.source == "resume.txt"
    finally:
        path.unlink(missing_ok=True)


def test_global_search_rejects_unsupported_generic_technical_questions() -> None:
    with temporary_index("null-retrieval") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "resume.md",
                    "Python 后端项目使用 Redis，负责接口性能优化和服务部署。",
                ),
                ("notes.md", "面试追问时先说结论，再说项目架构和技术方案。"),
            ]
        )

        assert kb.search("Python GIL 是什么？") == []
        assert kb.search("TCP 三次握手为什么是三次？") == []
        assert kb.search("反转链表怎么写？") == []
        assert kb.search("项目用了什么架构？") == []


def test_hr_profile_questions_never_fall_through_to_project_chunks() -> None:
    with temporary_index("hr-profile-routing") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "profile.md",
                    "schema: interview-kb/v1\n"
                    "## 基本信息\n"
                    "### 自我介绍\n我擅长把 AI 方案落成稳定服务。\n"
                    "## 项目 01：招聘系统\n"
                    "### 摘要\n系统会生成录用建议和人员准入结果。",
                )
            ]
        )

        for question in ("为什么录用你？", "你的缺点是什么？"):
            results = kb.search(question, top_k=3)
            assert all(result.chunk.kind == "basic_child" for result in results)


def test_global_search_requires_real_identifier_and_reranks_its_chunk() -> None:
    with temporary_index("identifier-coverage") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                ("noise.md", "这是一段很长的项目面试追问与架构复盘材料。" * 8),
                ("retrieval.md", "物料检索使用 BM25 与向量混合召回。"),
            ]
        )

        results = kb.search("什么是 BM25？", top_k=2)

        assert [result.chunk.source for result in results] == ["retrieval.md"]


def test_index_persists() -> None:
    path = Path(".test-index.json")
    try:
        KnowledgeBase(path).replace_documents([("resume.md", "Python 后端开发经验五年")])
        reloaded = KnowledgeBase(path)
        assert len(reloaded.chunks) == 1
        assert reloaded.search("Python 经验")[0].chunk.source == "resume.md"
    finally:
        path.unlink(missing_ok=True)


def test_extract_utf8_text() -> None:
    assert extract_text("resume.txt", "中文简历".encode()) == "中文简历"


def test_corrupt_index_does_not_prevent_startup() -> None:
    path = Path(f".test-corrupt-index-{uuid4().hex}.json")
    try:
        path.write_text('{"chunks": [', encoding="utf-8")

        kb = KnowledgeBase(path)

        assert kb.chunks == []
        assert "知识库索引读取失败" in kb.load_error
        assert kb.search("任何问题") == []
    finally:
        path.unlink(missing_ok=True)


def test_search_never_observes_half_rebuilt_index() -> None:
    path = Path(f".test-concurrent-index-{uuid4().hex}.json")
    kb = KnowledgeBase(path)
    kb.replace_documents([("old.md", "旧项目 Python 服务")])
    rebuild_started = threading.Event()
    allow_rebuild = threading.Event()
    search_finished = threading.Event()
    original_rebuild = kb._rebuild_stats

    def paused_rebuild(chunks) -> None:
        # Deliberately create the inconsistent state that used to be visible
        # between assignments in _rebuild_stats().  replace_documents holds the
        # knowledge-base lock, so a concurrent search must not enter here.
        kb.chunks = chunks
        rebuild_started.set()
        assert allow_rebuild.wait(timeout=1)
        original_rebuild(chunks)

    kb._rebuild_stats = paused_rebuild  # type: ignore[method-assign]
    try:
        replacer = threading.Thread(
            target=lambda: kb.replace_documents([("new.md", "新项目 LangGraph 服务")])
        )
        replacer.start()
        assert rebuild_started.wait(timeout=1)

        found: list = []

        def search() -> None:
            found.extend(kb.search("LangGraph", top_k=1))
            search_finished.set()

        searcher = threading.Thread(target=search)
        searcher.start()
        time.sleep(0.03)
        assert not search_finished.is_set()

        allow_rebuild.set()
        replacer.join(timeout=1)
        searcher.join(timeout=1)
        assert not replacer.is_alive()
        assert not searcher.is_alive()
        assert found[0].chunk.source == "new.md"
    finally:
        allow_rebuild.set()
        path.unlink(missing_ok=True)
        for temporary_path in path.parent.glob(f"{path.name}.*.tmp"):
            temporary_path.unlink(missing_ok=True)


def test_project_topics_merge_resume_and_supplement_by_conservative_identity(
) -> None:
    with temporary_index("topic-merge") as path:
        kb = KnowledgeBase(path)

        kb.replace_documents(
            [
                (
                    "candidate-resume.md",
                    "项目经历\n项目一：陕汽项目\n负责物料编码和 BOM 影响分析。",
                ),
                (
                    "陕汽项目手稿.md",
                    "# 陕汽项目手稿\n详细记录了 Windchill 升级和回退方案。",
                ),
            ]
        )

        assert len(kb.project_topics) == 1
        topic = kb.project_topics[0]
        assert topic.name == "陕汽项目"
        assert "陕汽项目手稿" in topic.aliases
        assert set(topic.sources) == {"candidate-resume.md", "陕汽项目手稿.md"}
        assert {chunk.source for chunk in kb.topic_references(topic.topic_id)} == set(
            topic.sources
        )
        match = kb.match_project_topic("请介绍一下陕汽项目")
        assert match is not None
        assert match.topic.topic_id == topic.topic_id
        assert kb.search_topic(topic, "Windchill 回退", top_k=1)[0].chunk.source == "陕汽项目手稿.md"


def test_similarly_named_projects_are_not_merged() -> None:
    with temporary_index("topic-distinct") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "resume.md",
                    "项目一：支付项目A\n支付宝渠道改造。\n\n"
                    "项目二：支付项目B\n微信渠道改造。",
                )
            ]
        )

        assert {topic.name for topic in kb.project_topics} == {"支付项目A", "支付项目B"}
        assert len({topic.topic_id for topic in kb.project_topics}) == 2
        match_a = kb.match_project_topic("支付项目A用了什么技术？")
        match_b = kb.match_project_topic("支付项目B用了什么技术？")
        assert match_a is not None and match_a.topic.name == "支付项目A"
        assert match_b is not None and match_b.topic.name == "支付项目B"
        references_a = set(match_a.topic.references)
        references_b = set(match_b.topic.references)
        assert references_a.isdisjoint(references_b)
        assert kb.search_topic(match_a.topic, "微信") == []


def test_same_customer_different_projects_remain_separate_across_files() -> None:
    with temporary_index("same-customer-distinct") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                ("resume.md", "项目一：陕汽供应链项目\n负责库存预测。"),
                ("陕汽质检项目手稿.md", "# 陕汽质检项目手稿\n负责缺陷分类。"),
            ]
        )

        assert {topic.name for topic in kb.project_topics} == {
            "陕汽供应链项目",
            "陕汽质检项目",
        }
        assert len({topic.topic_id for topic in kb.project_topics}) == 2


def test_version_one_index_derives_topic_metadata_without_rewriting(
) -> None:
    with temporary_index("legacy-topic") as path:
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "chunks": [
                        {
                            "text": "项目一：风控项目\n使用 Python 和 Redis。",
                            "source": "resume.md",
                            "chunk_id": 0,
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        kb = KnowledgeBase(path)

        assert kb.index_version == 1
        assert len(kb.index_fingerprint) == 64
        assert [document.name for document in kb.document_sources] == ["resume.md"]
        assert [topic.name for topic in kb.project_topics] == ["风控项目"]
        assert kb.load_error == ""
        assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1


def test_corrupt_topic_metadata_falls_back_without_losing_chunks(
) -> None:
    with temporary_index("corrupt-topic") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents([("resume.md", "项目一：推荐项目\n使用 Milvus 检索。")])
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["project_topics"][0]["references"][0]["chunk_id"] = 999
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        reloaded = KnowledgeBase(path)

        assert len(reloaded.chunks) == 1
        assert [topic.name for topic in reloaded.project_topics] == ["推荐项目"]
        assert "项目话题元数据已重建" in reloaded.load_error
        assert reloaded.search("Milvus")


def test_current_topic_metadata_is_stable_after_reload() -> None:
    with temporary_index("stable-topic") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                ("resume.md", "项目一：医疗问答项目\n负责 RAG 检索。"),
                ("notes.md", "这是一份没有项目标题的通用求职备注。"),
            ]
        )
        before_topics = kb.project_topics
        before_documents = kb.document_sources
        before_fingerprint = kb.index_fingerprint

        reloaded = KnowledgeBase(path)

        assert reloaded.index_version == 4
        assert reloaded.index_fingerprint == before_fingerprint
        assert reloaded.project_topics == before_topics
        assert reloaded.document_sources == before_documents
        assert len(reloaded.document_sources) == 2
        assert reloaded.load_error == ""


def test_resume_first_occurrence_controls_project_display_order_even_if_supplement_uploaded_first(
) -> None:
    with temporary_index("project-display-order") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "安防项目手稿.md",
                    "# 安防项目手稿\n补充摄像头接入和告警治理细节。",
                ),
                (
                    "candidate-resume.md",
                    "项目经历\n"
                    "项目一：智云项目\n负责云资源编排。\n\n"
                    "项目二：安防项目\n负责视频告警。",
                ),
            ]
        )

        assert [(topic.display_order, topic.name) for topic in kb.project_topics] == [
            (1, "智云项目"),
            (2, "安防项目"),
        ]
        assert set(kb.project_topics[1].sources) == {
            "candidate-resume.md",
            "安防项目手稿.md",
        }

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert [topic["display_order"] for topic in payload["project_topics"]] == [1, 2]
        assert [topic.name for topic in KnowledgeBase(path).project_topics] == [
            "智云项目",
            "安防项目",
        ]


def test_project_order_has_stable_upload_order_fallback_without_a_resume() -> None:
    with temporary_index("project-order-fallback") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                ("zeta.md", "# 智云项目\n负责云资源编排。"),
                ("alpha.md", "# 安防项目\n负责视频告警。"),
            ]
        )

        assert [(topic.display_order, topic.name) for topic in kb.project_topics] == [
            (1, "智云项目"),
            (2, "安防项目"),
        ]
        assert KnowledgeBase(path).project_topics == kb.project_topics


def test_project_ordinal_resolution_is_conservative_and_supports_spoken_variants(
) -> None:
    with temporary_index("project-ordinal") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "resume.md",
                    "项目经历\n"
                    "项目一：智云项目\n负责云资源编排。\n\n"
                    "项目二：安防项目\n负责视频告警。",
                )
            ]
        )
        first, second = kb.project_topics

        for wording in ("介绍一下第一个项目", "第1个项目做了什么", "项目一用了什么技术"):
            match = kb.resolve_project_ordinal(wording)
            assert match is not None and match.topic.topic_id == first.topic_id
        for wording in ("第二个项目有什么难点", "最后一个项目的结果如何"):
            match = kb.resolve_project_ordinal(wording)
            assert match is not None and match.topic.topic_id == second.topic_id

        previous = kb.resolve_project_ordinal(
            "上一个项目呢？",
            active_topic_id=second.topic_id,
        )
        following = kb.resolve_project_ordinal(
            "后一个项目呢？",
            active_topic_id=first.topic_id,
        )
        assert previous is not None and previous.topic.topic_id == first.topic_id
        assert following is not None and following.topic.topic_id == second.topic_id
        assert kb.resolve_project_ordinal("第三个项目做了什么") is None
        assert kb.resolve_project_ordinal("项目一共有多少人？") is None
        assert kb.resolve_project_ordinal("这个项目一开始是怎么做的？") is None
        assert kb.resolve_project_ordinal("第一个项目和第二个项目有什么区别？") is None


def test_multiple_project_api_supports_named_and_ordinal_comparisons() -> None:
    with temporary_index("multi-project-match") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "resume.md",
                    "项目一：智云项目\n负责云资源编排。\n\n"
                    "项目二：安防项目\n负责视频告警。",
                )
            ]
        )

        named = kb.match_project_topics("比较安防项目和智云项目的架构")
        ordinal = kb.resolve_project_ordinals("第二个项目和第一个项目有什么区别")
        elided = kb.match_project_topics("第一个和第二个项目的难点分别是什么")

        assert [match.topic.name for match in named] == ["安防项目", "智云项目"]
        assert [match.topic.name for match in ordinal] == ["安防项目", "智云项目"]
        assert [match.topic.name for match in elided] == ["智云项目", "安防项目"]
        assert kb.resolve_project_ordinals("第一个和第三个项目的区别") == ()


def test_multiple_project_api_does_not_expand_an_ambiguous_customer_prefix() -> None:
    with temporary_index("multi-project-ambiguous-prefix") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "resume.md",
                    "项目一：玛氏人员准入项目\n负责准入流程。\n\n"
                    "项目二：陕重汽器件治理项目\n负责器件选型。\n\n"
                    "项目三：陕重汽 PLM 升级项目\n负责版本迁移。",
                )
            ]
        )

        matches = kb.match_project_topics("陕重汽项目和玛氏项目有什么区别？")

        assert [match.topic.name for match in matches] == ["玛氏人员准入项目"]


CANONICAL_INTERVIEW_KB = """---
schema: interview-kb/v1
title: 测试面试知识库
source_files:
  - resume.docx
---

# 面试知识库

## 基本信息

### 自我介绍

我有四年 AI 应用与工业数据交付经验。

## 项目 01：食品工厂人员准入 Multi-Agent

> 别名：玛氏人员准入；玛氏 Multi-Agent
> 来源：resume.docx；notes.md

### 摘要

使用 LangGraph 编排人员准入流程，并在关键节点人工复核。

### 状态编排与 Agent 分工

主 Agent 根据状态路由四个 Subagent，Checkpoint 支持中断恢复。

### 成果与状态

五阶段流程已经端到端落地，录用决策可审计。

## 项目 02：器件物料智能治理

> 别名：陕重汽器件治理；物料治理
> 来源：resume.docx

### 摘要

识别重复物料并辅助工程师选择替代器件。

### 成果与评估口径

重复物料识别准确率约 85%，Top10 命中率约 90%。

## 补充问答

### 单 Agent 与多 Agent 选择

复杂状态、权限隔离和中断恢复场景更适合多 Agent；简单任务优先单 Agent。
"""


def test_compound_project_question_splits_into_stable_facets() -> None:
    facets = split_project_query_facets(
        "说说项目背景、你的职责、整体架构和难点，最终结果、指标以及部署方式"
    )

    assert [facet.key for facet in facets] == [
        "background",
        "responsibility",
        "architecture",
        "challenges",
        "results",
        "metrics",
        "deployment",
    ]
    assert all(facet.label and facet.query for facet in facets)
    assert split_project_query_facets("请介绍这个项目")[0].key == "overview"


def test_topic_facet_search_returns_independent_focused_results() -> None:
    with temporary_index("facet-search") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "facet-kb.md",
                    "schema: interview-kb/v1\n"
                    "## 项目 01：支付风控平台\n"
                    "### 摘要\n支付风控服务。\n"
                    "### 项目背景与业务目标\n解决盗刷风险，目标是降低损失。\n"
                    "### 个人职责与贡献\n我负责特征服务和规则引擎。\n"
                    "### 技术架构与流程\n网关连接规则引擎、模型服务和消息队列。\n"
                    "### 项目难点与可靠性\n高峰流量下通过降级和重试兜底。\n"
                    "### 成果与评估指标\n延迟降低 40%，命中率提升 12%。\n"
                    "### 部署与上线\n使用 Docker 在生产环境滚动部署。",
                )
            ]
        )

        groups = kb.search_topic_facets(
            kb.project_topics[0],
            "说说项目背景、你的职责、整体架构和难点，最终结果、指标以及部署方式",
            top_k_per_facet=1,
        )

        assert [group.facet.key for group in groups] == [
            "background",
            "responsibility",
            "architecture",
            "challenges",
            "results",
            "metrics",
            "deployment",
        ]
        assert [group.results[0].chunk.section for group in groups] == [
            "项目背景与业务目标",
            "个人职责与贡献",
            "技术架构与流程",
            "项目难点与可靠性",
            "成果与评估指标",
            "成果与评估指标",
            "部署与上线",
        ]


def test_facet_search_prefers_curated_section_over_repeated_generic_terms() -> None:
    with temporary_index("facet-section-priority") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "facet-priority.md",
                    "schema: interview-kb/v1\n"
                    "## 项目 01：检索平台\n"
                    "### 摘要\n项目包含指标、部署、职责、难点等内容。\n"
                    "### 业务背景与目标\n业务侧也提到了指标这个词。\n"
                    "### 成果与评估口径\n离线 Recall@10 达到 92%。\n"
                    "### 部署方式\nDocker 部署并支持滚动发布。",
                )
            ]
        )

        groups = kb.search_topic_facets(
            kb.project_topics[0],
            "这个项目的最终指标和部署方式是什么？",
            top_k_per_facet=1,
        )

        by_key = {group.facet.key: group.results[0].chunk.section for group in groups}
        assert by_key["metrics"] == "成果与评估口径"
        assert by_key["deployment"] == "部署方式"


def test_canonical_interview_kb_uses_parent_child_chunks() -> None:
    with temporary_index("canonical-parent-child") as path:
        kb = KnowledgeBase(path)

        count = kb.replace_documents([("面试知识库.md", CANONICAL_INTERVIEW_KB)])

        assert count == 7
        assert [topic.name for topic in kb.project_topics] == [
            "食品工厂人员准入 Multi-Agent",
            "器件物料智能治理",
        ]
        assert "玛氏人员准入" in kb.project_topics[0].aliases
        assert "陕重汽器件治理" in kb.project_topics[1].aliases
        assert {chunk.kind for chunk in kb.chunks} == {
            "basic_child",
            "project_summary",
            "project_child",
            "supplement_child",
        }
        assert all("检索主题：" in chunk.text for chunk in kb.chunks)


def test_canonical_topic_search_adds_summary_and_relevant_guidance() -> None:
    with temporary_index("canonical-topic-search") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents([("面试知识库.md", CANONICAL_INTERVIEW_KB)])
        topic = kb.project_topics[0]

        results = kb.search_topic(
            topic,
            "项目架构为什么使用多 Agent 状态编排？",
            top_k=4,
        )

        assert results[0].chunk.kind == "project_summary"
        assert any(result.chunk.section == "状态编排与 Agent 分工" for result in results)
        assert any(result.chunk.kind == "supplement_child" for result in results)
        assert all(
            result.chunk.parent != "项目 02：器件物料智能治理"
            for result in results
        )


def test_canonical_generic_search_attaches_project_summary() -> None:
    with temporary_index("canonical-generic-search") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents([("面试知识库.md", CANONICAL_INTERVIEW_KB)])

        results = kb.search("重复物料识别的准确率和成果", top_k=3)

        assert results[0].chunk.section == "成果与评估口径"
        assert results[1].chunk.kind == "project_summary"
        assert results[0].chunk.parent == results[1].chunk.parent


def test_canonical_chunk_metadata_survives_reload() -> None:
    with temporary_index("canonical-reload") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents([("面试知识库.md", CANONICAL_INTERVIEW_KB)])

        reloaded = KnowledgeBase(path)

        assert reloaded.index_version == 4
        assert reloaded.chunks == kb.chunks
        assert reloaded.project_topics == kb.project_topics


def test_spoken_project_alias_prefix_is_unique_and_project_scoped() -> None:
    with temporary_index("spoken-alias-prefix") as path:
        kb = KnowledgeBase(path)
        kb.replace_documents(
            [
                (
                    "resume.md",
                    "项目一：玛氏食品工厂人员准入\n负责准入流程。\n\n"
                    "项目二：陕重汽器件物料智能治理\n负责器件选型。\n\n"
                    "项目三：陕重汽 Windchill PLM 升级\n负责版本迁移。",
                )
            ]
        )

        mars = kb.match_project_topic("玛氏项目的材料识别怎么做？")
        component = kb.match_project_topic("陕重汽器件选型项目有什么难点？")

        assert mars is not None
        assert mars.topic.name == "玛氏食品工厂人员准入"
        assert component is not None
        assert component.topic.name == "陕重汽器件物料智能治理"
        assert kb.match_project_topic("玛氏是什么公司？") is None
        assert kb.match_project_topic("陕重汽项目做了什么？") is None
