from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).parents[1] / "app.py"


def test_forced_viewer_mode_only_renders_mobile_answer_surface() -> None:
    controller = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    controller.session_state.history = [
        {"id": 2, "time": "10:02", "question": "最新问题", "answer": "答案二", "sources": []},
        {"id": 1, "time": "10:01", "question": "前一道问题", "answer": "答案一", "sources": []},
    ]
    controller.session_state.answer_sequence = 2
    controller.session_state.selected_answer_id = 2
    controller.session_state.follow_latest = True
    controller.run(timeout=20)

    app = AppTest.from_file(str(APP_PATH))
    app.query_params["view"] = "1"
    app.run(timeout=20)

    assert not app.exception
    assert app.markdown[0].value == "### 面试答案"
    assert not app.text_input
    # Streamlit's AppTest has no dedicated ``file_uploader`` property in some
    # releases; the generic element lookup is stable across those versions.
    assert not app.get("file_uploader")
    assert "开始监听" not in [button.label for button in app.button]
    assert "停止" not in [button.label for button in app.button]

    older = next(button for button in app.button if button.label == "Q1｜前一道问题")
    older.click().run(timeout=20)

    assert app.session_state.selected_answer_id == 1
    assert app.session_state.follow_latest is False
    assert any(markdown.value == "答案一" for markdown in app.markdown)
