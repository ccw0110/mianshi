from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from interview_assistant.knowledge import KnowledgeBase


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_SOURCE = PROJECT_ROOT / "data" / "面试知识库.md"

EXPECTED_PROJECTS = [
    "玛氏食品工厂人员准入 Multi-Agent",
    "陕重汽器件物料智能治理",
    "医学院学生问答竞赛与练习系统",
    "天合光能电池生产数据质检与异常归因",
    "南京长安汽车制造数据可视化系统",
    "陕重汽 Windchill PLM 升级与业务定制",
]


@pytest.fixture()
def interview_kb() -> KnowledgeBase:
    index_path = (
        PROJECT_ROOT / ".test-tmp" / f"interview-kb-{uuid4().hex}.json"
    )
    knowledge = KnowledgeBase(index_path)
    knowledge.replace_documents(
        [(KNOWLEDGE_SOURCE.name, KNOWLEDGE_SOURCE.read_text(encoding="utf-8"))]
    )
    try:
        yield knowledge
    finally:
        index_path.unlink(missing_ok=True)


def test_real_interview_kb_has_six_ordered_parent_topics(
    interview_kb: KnowledgeBase,
) -> None:
    assert len(interview_kb.chunks) == 58
    assert [topic.name for topic in interview_kb.project_topics] == EXPECTED_PROJECTS
    assert all(topic.references for topic in interview_kb.project_topics)
    assert {chunk.kind for chunk in interview_kb.chunks} == {
        "basic_child",
        "project_summary",
        "project_child",
        "supplement_child",
    }


@pytest.mark.parametrize(
    ("query", "expected_section"),
    [
        ("请做一下自我介绍", "自我介绍"),
        ("为什么从上一家公司离职？", "离职理由及空窗期说明"),
    ],
)
def test_basic_questions_do_not_pull_project_noise(
    interview_kb: KnowledgeBase,
    query: str,
    expected_section: str,
) -> None:
    results = interview_kb.search(query, top_k=3)

    assert results[0].chunk.section == expected_section
    assert all(result.chunk.kind == "basic_child" for result in results)


@pytest.mark.parametrize(
    ("query", "project_name", "expected_section"),
    [
        (
            "玛氏项目的材料识别为什么要用 OCR？",
            EXPECTED_PROJECTS[0],
            "材料解析与资格审查",
        ),
        (
            "陕重汽器件选型为什么先分类再选 Schema？",
            EXPECTED_PROJECTS[1],
            "Datasheet 解析与智能选型",
        ),
        (
            "两个学生同时抢答时怎么保证只有一个成功？",
            EXPECTED_PROJECTS[2],
            "实时抢答与并发控制",
        ),
        (
            "天合光能项目 88% 的准确率是怎么计算的？",
            EXPECTED_PROJECTS[3],
            "成果与评估口径",
        ),
        (
            "南京长安项目的 265 条责任项是什么？",
            EXPECTED_PROJECTS[4],
            "成果与状态",
        ),
        (
            "Windchill 升级迁移怎么保证数据不丢？",
            EXPECTED_PROJECTS[5],
            "升级迁移与工程保障",
        ),
    ],
)
def test_real_project_questions_retrieve_parent_and_focused_child(
    interview_kb: KnowledgeBase,
    query: str,
    project_name: str,
    expected_section: str,
) -> None:
    match = interview_kb.match_project_topic(query)
    project_order = EXPECTED_PROJECTS.index(project_name) + 1
    expected_parent = f"项目 {project_order:02d}：{project_name}"
    if match is not None:
        assert match.topic.name == project_name
        results = interview_kb.search_topic(match.topic, query, top_k=4)
        assert results[0].chunk.kind == "project_summary"
    else:
        # A question can identify the project by a highly specific technical
        # scenario even when it does not say the project name.
        results = interview_kb.search(query, top_k=3)

    assert expected_section in {result.chunk.section for result in results[:3]}
    assert any(result.chunk.kind == "project_summary" for result in results)
    assert all(
        result.chunk.parent == expected_parent
        for result in results
        if result.chunk.kind.startswith("project_")
    )


def test_non_topic_questions_can_retrieve_project_parent_context(
    interview_kb: KnowledgeBase,
) -> None:
    results = interview_kb.search(
        "BOM 变更影响为什么不能交给大模型推理？",
        top_k=3,
    )

    assert results[0].chunk.section == "BOM 变更影响分析"
    assert results[1].chunk.kind == "project_summary"
    assert results[0].chunk.parent == results[1].chunk.parent


def test_supplement_query_prefers_deployment_guidance(
    interview_kb: KnowledgeBase,
) -> None:
    results = interview_kb.search(
        "数据不能出域时 Embedding 和 Rerank 怎么部署？",
        top_k=3,
    )

    assert results[0].chunk.parent == "补充问答"
    assert results[0].chunk.section == "本地部署与服务复用追问"
    assert results[1].chunk.section == "自部署、云 API 与服务化取舍"


def test_shared_customer_name_does_not_guess_between_two_projects(
    interview_kb: KnowledgeBase,
) -> None:
    assert interview_kb.match_project_topic("陕重汽项目做了什么？") is None


def test_last_project_does_not_bleed_into_supplement_parent(
    interview_kb: KnowledgeBase,
) -> None:
    last_topic = interview_kb.project_topics[-1]
    references = interview_kb.topic_references(last_topic)

    assert references
    assert all(chunk.parent.startswith("项目 06：") for chunk in references)
    assert all(chunk.kind.startswith("project_") for chunk in references)
