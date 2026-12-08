from interview_assistant.transcript_text import clean_transcript, correct_domain_terms


def test_common_noise_hallucinations_are_removed() -> None:
    assert clean_transcript("谢谢观看，欢迎点赞订阅") == ""
    assert clean_transcript("字幕由 Amara.org 社区提供") == ""


def test_repetitive_noise_is_removed() -> None:
    assert clean_transcript("啊啊啊啊啊啊啊啊") == ""


def test_real_question_is_preserved() -> None:
    assert clean_transcript("请介绍一下 LangGraph 的核心概念？") == "请介绍一下 LangGraph 的核心概念？"


def test_question_mentioning_a_noise_phrase_is_not_deleted() -> None:
    question = "Whisper 为什么会识别出‘谢谢观看’？"
    assert clean_transcript(question) == question


def test_fuzzy_domain_term_correction() -> None:
    text, corrections = correct_domain_terms("什么是 BMR25？", "BM25 RAG LangGraph")
    assert text == "什么是 BM25？"
    assert corrections == [("BMR25", "BM25")]


def test_spelled_out_term_is_joined_and_corrected() -> None:
    text, corrections = correct_domain_terms("什么是 B M R 25？", "BM25 RAG LangGraph")
    assert text == "什么是 BM25？"
    assert corrections == [("BMR25", "BM25")]


def test_explicit_custom_alias() -> None:
    text, corrections = correct_domain_terms("介绍一下 GraphRack", "GraphRack=GraphRAG")
    assert text == "介绍一下 GraphRAG"
    assert corrections == [("GraphRack", "GraphRAG")]


def test_short_domain_term_does_not_rewrite_ordinary_english() -> None:
    text, corrections = correct_domain_terms(
        "This is too many tools.",
        "Agent Tool MCP",
    )

    assert text == "This is too many tools."
    assert corrections == []


def test_short_latin_alias_does_not_modify_a_larger_word() -> None:
    text, corrections = correct_domain_terms("storage 怎么设计？", "rag=RAG")

    assert text == "storage 怎么设计？"
    assert corrections == []
