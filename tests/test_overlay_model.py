from interview_assistant.overlay_model import (
    FAILED_ANSWER_NOTICE,
    answer_text_for_display,
    choose_answer_font_size,
    compact_answer_text,
    cue_answer_text,
    move_overlay_selection,
    navigable_snapshot_ids,
    revision_draft_target_id,
    resolve_overlay_selection,
    selected_snapshot_item,
    snapshot_navigation_items,
)


def _snapshot(draft: bool = False) -> dict:
    return {
        "draft_question": "正在生成的问题" if draft else "",
        "draft_answer": "流式答案" if draft else "",
        "history": [
            {"id": 2, "question": "最新问题", "answer": "答案二"},
            {"id": 1, "question": "旧问题", "answer": "答案一"},
        ],
    }


def test_overlay_cursor_uses_draft_then_newest_order() -> None:
    snapshot = _snapshot(draft=True)
    assert navigable_snapshot_ids(snapshot) == ["draft", 2, 1]
    assert resolve_overlay_selection(snapshot, 1, follow_latest=True) == "draft"
    assert move_overlay_selection(snapshot, "draft", 1) == 2
    assert move_overlay_selection(snapshot, 2, 1) == 1
    assert move_overlay_selection(snapshot, 1, 1) == 1


def test_overlay_keeps_selected_history_when_not_following() -> None:
    snapshot = _snapshot()
    assert resolve_overlay_selection(snapshot, 1, follow_latest=False) == 1
    assert selected_snapshot_item(snapshot, 1)["answer"] == "答案一"


def test_finished_draft_falls_back_to_newest_answer() -> None:
    snapshot = _snapshot()
    assert resolve_overlay_selection(snapshot, "draft", follow_latest=False) == 2


def test_history_rows_match_cursor_order() -> None:
    rows = snapshot_navigation_items(_snapshot(draft=True))
    assert [row["id"] for row in rows] == ["draft", 2, 1]
    assert rows[0]["generating"] is True
    assert rows[0]["failed"] is False
    assert rows[1]["question"] == "最新问题"


def test_compact_answer_removes_wasted_blank_rows() -> None:
    assert compact_answer_text("第一段\n\n\n第二段\r\n\r\n第三段") == "第一段\n第二段\n第三段"


def test_long_answer_uses_smaller_font_while_short_answer_stays_readable() -> None:
    short_size = choose_answer_font_size("这是一个简短回答。", 560, 300)
    long_size = choose_answer_font_size("这是较长的中文回答。" * 80, 560, 300)
    assert short_size == 14
    assert 12 <= long_size < short_size


def test_long_prose_becomes_one_opener_and_three_cues() -> None:
    answer = (
        "我的结论是先保证主链路稳定。"
        "第一步我会明确流量和延迟目标，并确定容量基线。"
        "第二步拆分读写链路，用缓存吸收热点流量。"
        "第三步补上限流、降级和可观测性。"
        "最后再根据压测结果逐项优化数据库。"
        "上线后还会按峰值留出冗余。"
        "监控侧覆盖吞吐、延迟、错误率和资源水位。"
        "出现异常时先降级非核心功能，再保护主链路。"
        "数据层通过分片和读写分离逐步扩展。"
        "整个方案会先小流量验证，再分阶段放量。"
        "每次扩容都以前一轮压测数据作为依据。"
    )

    cues = cue_answer_text(answer)

    assert cues.startswith("我的结论是先保证主链路稳定。")
    assert cues.count("• ") == 3
    assert "上线后" not in cues


def test_cue_view_never_truncates_code() -> None:
    answer = "思路如下。\n```python\n" + "print('x')\n" * 60 + "```"
    assert cue_answer_text(answer) == compact_answer_text(answer)


def test_more_available_space_never_chooses_a_smaller_font() -> None:
    answer = "混合 BM25、RAG 和 Agent 的项目架构说明。" * 30
    compact_size = choose_answer_font_size(answer, 420, 220)
    roomy_size = choose_answer_font_size(answer, 700, 420)
    assert roomy_size >= compact_size


def test_failed_answer_keeps_partial_and_adds_concise_notice() -> None:
    item = {"answer": "已经生成的半段答案", "failed": True}

    assert answer_text_for_display(item) == f"已经生成的半段答案\n{FAILED_ANSWER_NOTICE}"


def test_failed_history_row_is_marked_for_navigation() -> None:
    snapshot = _snapshot()
    snapshot["history"][0]["failed"] = True

    rows = snapshot_navigation_items(snapshot)

    assert rows[0]["failed"] is True
    assert rows[1]["failed"] is False


def test_revision_draft_reuses_saved_cursor_row_and_streams_in_place() -> None:
    snapshot = _snapshot()
    snapshot["history"][0]["turn_id"] = "turn-2"
    snapshot.update(
        {
            "draft_question": "最新问题，加上迟到补充",
            "draft_answer": "修订流式首段",
            "draft_turn_id": "turn-2",
            "draft_revision": 2,
            "draft_revision_of": snapshot["history"][0]["id"],
        }
    )

    assert revision_draft_target_id(snapshot) == 2
    assert navigable_snapshot_ids(snapshot) == [2, 1]
    rows = snapshot_navigation_items(snapshot)
    assert rows[0]["question"] == "最新问题，加上迟到补充"
    assert rows[0]["generating"] is True
    assert rows[0]["revising"] is True
    selected = selected_snapshot_item(snapshot, 2)
    assert selected["answer"] == "修订流式首段"
    assert selected["generating"] is True


def test_revision_keeps_first_pass_visible_before_new_stream_has_text() -> None:
    snapshot = _snapshot()
    snapshot.update(
        {
            "draft_question": "补完整的问题",
            "draft_answer": "",
            "draft_turn_id": "turn-2",
            "draft_revision_of": 2,
        }
    )

    selected = selected_snapshot_item(snapshot, 2)
    assert navigable_snapshot_ids(snapshot) == [2, 1]
    assert selected["answer"] == "答案二"
    assert selected["question"] == "补完整的问题"
    assert selected["revising"] is True


def test_empty_new_draft_does_not_steal_visible_saved_answer() -> None:
    snapshot = _snapshot()
    snapshot.update(
        {
            "draft_question": "刚识别出的下一题",
            "draft_answer": "",
            "draft_turn_id": "turn-3",
        }
    )

    assert navigable_snapshot_ids(snapshot) == [2, 1]
    assert resolve_overlay_selection(snapshot, 2, follow_latest=True) == 2
