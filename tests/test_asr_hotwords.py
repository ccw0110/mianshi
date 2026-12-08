from dataclasses import dataclass

from interview_assistant.asr_hotwords import (
    build_asr_hotwords,
    project_hotword_terms,
)


@dataclass(frozen=True)
class Topic:
    name: str
    aliases: tuple[str, ...]


def test_project_names_and_aliases_are_added_and_deduplicated() -> None:
    topics = (
        Topic("陕汽项目", ("陕汽", "陕汽项目", "陕汽重卡项目")),
        Topic("玛氏项目", ("玛氏",)),
    )

    result = build_asr_hotwords("RAG BM25", "BM25 BMR25=BM25", topics)

    assert result.split().count("BM25") == 1
    assert "BMR25=BM25" in result.split()
    assert "陕汽项目" in result
    assert "陕汽重卡项目" in result
    assert "玛氏项目" in result


def test_mapping_topics_and_canonical_names_precede_aliases() -> None:
    topics = {
        "陕汽项目": {"aliases": ["陕汽", "重复", "别名三"]},
        "玛氏项目": {"aliases": ["玛氏", "重复"]},
    }

    assert project_hotword_terms(topics, max_aliases_per_topic=2) == (
        "陕汽项目",
        "玛氏项目",
        "陕汽",
        "重复",
        "玛氏",
    )


def test_limits_never_cut_a_term_and_are_deterministic() -> None:
    topics = (Topic("陕汽项目", ("陕汽项目手稿",)), Topic("玛氏项目", ("玛氏",)))

    first = build_asr_hotwords("AI", "", topics, max_chars=9, max_terms=10)
    second = build_asr_hotwords("AI", "", topics, max_chars=9, max_terms=10)

    assert first == second == "AI 陕汽项目"
    assert len(first) <= 9


def test_topic_and_alias_count_are_bounded() -> None:
    topics = tuple(Topic(f"项目{i}", tuple(f"别名{i}-{j}" for j in range(8))) for i in range(50))

    terms = project_hotword_terms(topics, max_topics=2, max_aliases_per_topic=1)

    assert terms == ("项目0", "项目1", "别名0-0", "别名1-0")


def test_unicode_and_case_duplicates_collapse() -> None:
    topics = (Topic("LangGraph", ("langgraph", "ＬａｎｇＧｒａｐｈ")),)

    assert build_asr_hotwords("LANGGRAPH", "", topics) == "LANGGRAPH"
