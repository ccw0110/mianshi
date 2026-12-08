from dataclasses import dataclass
from pathlib import Path

from interview_assistant.topic_summary import (
    ProjectTopicSummary,
    document_sources,
    escape_markdown_label,
    indexable_documents,
    project_topic_summaries,
)


@dataclass(frozen=True)
class FakeDocumentSource:
    name: str
    chunk_count: int


@dataclass(frozen=True)
class FakeTopic:
    name: str
    aliases: tuple[str, ...]
    sources: tuple[str, ...]
    display_order: int = 1


class FakeKnowledgeBase:
    document_sources = (
        FakeDocumentSource("候选人简历.pdf", 8),
        FakeDocumentSource("陕汽项目手稿.md", 5),
    )
    project_topics = (
        FakeTopic(
            "陕汽项目",
            ("陕汽", "陕汽项目", "陕汽重卡项目"),
            ("候选人简历.pdf", "陕汽项目手稿.md"),
        ),
    )
    chunks = ()


def test_frontend_reads_normalized_topics_and_persisted_sources() -> None:
    knowledge = FakeKnowledgeBase()

    assert document_sources(knowledge) == ("候选人简历.pdf", "陕汽项目手稿.md")
    assert project_topic_summaries(knowledge) == (
        # The canonical name is deliberately omitted from aliases in the UI.
        ProjectTopicSummary(
            name="陕汽项目",
            aliases=("陕汽", "陕汽重卡项目"),
            sources=("候选人简历.pdf", "陕汽项目手稿.md"),
            display_order=1,
        ),
    )


def test_frontend_adapts_mapping_payload_and_merges_duplicate_topics() -> None:
    knowledge = type(
        "MappingKnowledge",
        (),
        {
            "project_topics": {
                "推荐平台": {
                    "aliases": ["推荐系统"],
                    "sources": ["resume.pdf"],
                },
                "推荐平台-duplicate": {
                    "name": "推荐平台",
                    "aliases": ["推荐中台"],
                    "sources": ["project.md", "resume.pdf"],
                },
            },
            "chunks": (),
        },
    )()

    assert project_topic_summaries(knowledge)[0].aliases == ("推荐系统", "推荐中台")
    assert project_topic_summaries(knowledge)[0].sources == ("resume.pdf", "project.md")
    assert project_topic_summaries(knowledge)[0].display_order == 1


def test_frontend_uses_backend_display_order_instead_of_iterable_order() -> None:
    knowledge = type(
        "OrderedKnowledge",
        (),
        {
            "project_topics": (
                {"name": "第二个项目", "display_order": 2},
                {"name": "第一个项目", "display_order": 1},
                {"name": "第三个项目", "display_order": 3},
            ),
            "chunks": (),
        },
    )()

    summaries = project_topic_summaries(knowledge)

    assert [(topic.display_order, topic.name) for topic in summaries] == [
        (1, "第一个项目"),
        (2, "第二个项目"),
        (3, "第三个项目"),
    ]


def test_legacy_topics_without_display_order_keep_input_order_and_numbering() -> None:
    knowledge = type(
        "LegacyTopicKnowledge",
        (),
        {
            "project_topics": (
                {"name": "先出现的项目"},
                {"name": "后出现的项目"},
            ),
            "chunks": (),
        },
    )()

    summaries = project_topic_summaries(knowledge)

    assert [(topic.display_order, topic.name) for topic in summaries] == [
        (1, "先出现的项目"),
        (2, "后出现的项目"),
    ]


def test_partial_or_invalid_mapping_order_falls_back_as_one_legacy_sequence() -> None:
    knowledge = type(
        "PartiallyUpgradedKnowledge",
        (),
        {
            "project_topics": (
                {"name": "输入第一项", "display_order": 2},
                {"name": "输入第二项"},
                {"name": "输入第三项", "display_order": 2},
            ),
            "chunks": (),
        },
    )()

    summaries = project_topic_summaries(knowledge)

    assert [(topic.display_order, topic.name) for topic in summaries] == [
        (1, "输入第一项"),
        (2, "输入第二项"),
        (3, "输入第三项"),
    ]


def test_document_source_fallback_deduplicates_and_hides_local_path() -> None:
    chunks = [
        type("Chunk", (), {"source": r"C:\private\简历.pdf"})(),
        type("Chunk", (), {"source": "简历.pdf"})(),
        type("Chunk", (), {"source": "项目手稿.md"})(),
    ]
    knowledge = type("LegacyKnowledge", (), {"chunks": chunks})()

    assert document_sources(knowledge) == ("简历.pdf", "项目手稿.md")


def test_topic_labels_are_markdown_escaped() -> None:
    assert escape_markdown_label("[陕汽]*项目*|手稿.md") == (
        r"\[陕汽\]\*项目\*\|手稿\.md"
    )


def test_all_empty_upload_is_rejected_before_replacing_old_index() -> None:
    try:
        indexable_documents((("扫描简历.pdf", "  \n"), ("空白.md", "")))
    except ValueError as exc:
        assert "原有索引已保留" in str(exc)
    else:
        raise AssertionError("all-empty uploads must be rejected")

    assert indexable_documents((("空白.md", ""), ("项目.md", "有效内容"))) == (
        ("项目.md", "有效内容"),
    )


def test_app_has_compact_persistent_index_confirmation_and_spinner() -> None:
    source = (Path(__file__).parents[1] / "app.py").read_text(encoding="utf-8")

    assert "索引确认｜" in source
    assert "正在提取资料、归一项目并建立索引" in source
    assert "render_knowledge_index_summary(knowledge_base)" in source
    assert "disabled=shared_state.listener_running" in source
    assert "for topic in topics:" in source
    assert 'topic_heading = f"{topic.display_order}. {safe_name}"' in source
