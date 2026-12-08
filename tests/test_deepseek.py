import json
import io

import httpx
import pytest

from interview_assistant.config import AnswerStyle, DeepSeekConfig
from interview_assistant.deepseek import (
    DeepSeekClient,
    answer_token_limit,
    build_messages,
    classify_question,
    looks_like_interview_prompt,
    should_use_resume,
    DeepSeekError,
)
from interview_assistant.knowledge import KnowledgeChunk, SearchResult


def test_default_answer_style_is_conversational_ai() -> None:
    style = AnswerStyle()

    assert style.preset == "真诚口语化"
    assert style.domain == "AI / 大模型"


def test_prompt_contains_style_and_reference() -> None:
    messages = build_messages(
        "介绍一下这个项目",
        AnswerStyle(
            preset="STAR 行为面试",
            target_seconds=90,
            custom_instruction="突出结果",
            domain="AI / 大模型",
        ),
        [SearchResult(KnowledgeChunk("项目吞吐提升两倍", "resume.pdf", 0), 1.2)],
    )
    system = messages[0]["content"]
    assert "STAR" in system
    assert "90 秒" in system
    assert "项目吞吐提升两倍" in system
    assert "RAG" in system
    assert "Tool" in system
    assert "可能来自语音识别" in system
    assert "陌生缩写不能被编造成新概念" in system
    assert "AI / 大模型" in system
    assert "不得编造" in system
    assert messages[1]["content"] == "介绍一下这个项目"


def test_simple_definition_is_short_and_skips_resume() -> None:
    style = AnswerStyle(target_seconds=90, domain="AI / 大模型")
    messages = build_messages("LangGraph 是什么？", style, [])
    system = messages[0]["content"]

    assert classify_question("LangGraph 是什么？") == "definition"
    assert should_use_resume("LangGraph 是什么？") is False
    assert "约 30 秒" in system
    assert "不要主动扩展选型" in system
    assert "不是必须逐项提及" in system


def test_missing_resume_match_still_requires_an_immediate_useful_answer() -> None:
    system = build_messages(
        "这个场景你会怎么设计？",
        AnswerStyle(),
        [],
        conversation=[("上一题", "已有上下文答案")],
    )[0]["content"]

    assert "没有直接命中资料也必须及时给出可说的答案" in system
    assert "优先使用上一轮上下文和已有资料" in system
    assert "不要先说“未检索到”“资料不足”或要求面试官重问" in system
    assert "不能假装亲历" in system


def test_missing_experience_evidence_falls_back_without_inventing_a_story() -> None:
    system = build_messages(
        "讲一次你处理团队冲突的经历",
        AnswerStyle(),
        [],
    )[0]["content"]

    assert "直接回答处理思路、判断依据和会采取的行动" in system
    assert "不得为了凑成经历而编造" in system
    assert "用精简 STAR 结构讲一件真实经历" not in system


def test_experience_question_can_use_resume() -> None:
    assert classify_question("介绍一下你做过的 RAG 项目") == "experience"
    assert should_use_resume("介绍一下你做过的 RAG 项目") is True


@pytest.mark.parametrize(
    ("question", "expected", "uses_resume"),
    [
        ("你的优势是什么？", "candidate_profile", True),
        ("为什么离职？", "candidate_profile", True),
        ("讲一次你处理团队冲突的经历", "behavioral_hr", True),
        ("手写一个 LRU", "coding", False),
        ("反转链表", "coding", False),
        ("设计一个百万 QPS 的短链系统", "system_design", False),
        ("Python GIL 怎么影响多线程？", "general", False),
        ("第一个项目和第二个项目有什么区别？", "multi_project", True),
        ("分别介绍一下这两个项目", "multi_project", True),
    ],
)
def test_real_interview_question_modes(
    question: str,
    expected: str,
    uses_resume: bool,
) -> None:
    assert classify_question(question) == expected
    assert should_use_resume(question) is uses_resume


def test_question_gate_rejects_incidental_conversation() -> None:
    assert looks_like_interview_prompt("LangGraph 是什么？") is True
    assert looks_like_interview_prompt("请介绍一下你做过的项目") is True
    assert looks_like_interview_prompt("今天中午我们去楼下吃饭") is False
    assert looks_like_interview_prompt("嗯好的") is False


@pytest.mark.parametrize(
    "question",
    [
        "反转链表",
        "手写一个 LRU",
        "说一下 GC",
        "两数之和",
        "JVM 内存模型",
        "TCP 三次握手",
        "你期望的薪资是多少",
        "为啥？",
    ],
)
def test_question_gate_accepts_terse_real_interview_prompts(question: str) -> None:
    assert looks_like_interview_prompt(question) is True


def test_answer_prompt_starts_with_a_standalone_spoken_opener() -> None:
    system = build_messages("手写一个 LRU", AnswerStyle(), [])[0]["content"]

    assert "第一句必须完整、可以独立说出口" in system
    assert "随后最多用3个短段落" in system
    assert "时间和空间复杂度" in system


def test_followup_messages_include_recent_turns_and_anchor_rule() -> None:
    messages = build_messages(
        "项目技术架构是什么？",
        AnswerStyle(),
        [],
        conversation=[("介绍一下星火项目", "我负责推荐链路。")],
        context_anchor="介绍一下星火项目",
    )

    assert "上下文锚点是：介绍一下星火项目" in messages[0]["content"]
    assert "如果当前题已经完整说明了另一个对象" in messages[0]["content"]
    assert "同名词必须沿用上文语义" in messages[0]["content"]
    assert "不得描写“候选人停顿、思考、回忆”等舞台动作" in messages[0]["content"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"] == "项目技术架构是什么？"


def test_recent_turns_let_model_resolve_an_unclassified_ellipsis() -> None:
    messages = build_messages(
        "技术架构呢？",
        AnswerStyle(),
        [],
        conversation=[("第一个项目架构", "第一个项目采用分层架构。")],
    )

    assert "先判断当前问题是否省略了主语" in messages[0]["content"]
    assert "不得把旧项目的事实带入一个无关的新问题" in messages[0]["content"]
    assert messages[-3:] == [
        {"role": "user", "content": "第一个项目架构"},
        {"role": "assistant", "content": "第一个项目采用分层架构。"},
        {"role": "user", "content": "技术架构呢？"},
    ]


def test_output_limit_tracks_effective_spoken_length() -> None:
    assert answer_token_limit("LangGraph 是什么？", 120) == 360
    assert answer_token_limit("介绍一下你做过的项目", 60) == 720
    assert answer_token_limit("介绍一下你做过的项目", 120) == 1200


def test_deepseek_client_reuses_injected_http_connection() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "简短回答"}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = DeepSeekClient(DeepSeekConfig(api_key="test-key"), http_client=http_client)
        first = client.answer("什么是 BM25？", AnswerStyle(), [])
        second = client.answer("什么是 RAG？", AnswerStyle(), [])

    assert first == second == "简短回答"
    assert len(requests) == 2
    assert requests[0]["max_tokens"] == 360


def test_deepseek_client_retries_one_transport_failure() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadError("SSLV3_ALERT_BAD_RECORD_MAC", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "重连成功"}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = DeepSeekClient(DeepSeekConfig(api_key="test-key"), http_client=http_client)
        answer = client.answer("什么是 RAG？", AnswerStyle(), [])

    assert answer == "重连成功"
    assert attempts == 2


def test_deepseek_client_retries_transient_http_status(monkeypatch) -> None:
    attempts = 0
    monkeypatch.setattr("interview_assistant.deepseek.time.sleep", lambda _delay: None)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="busy", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "恢复成功"}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = DeepSeekClient(DeepSeekConfig(api_key="test-key"), http_client=http_client)
        assert client.answer("什么是 RAG？", AnswerStyle(), []) == "恢复成功"

    assert attempts == 3


def test_deepseek_client_does_not_retry_authentication_error(monkeypatch) -> None:
    attempts = 0
    monkeypatch.setattr("interview_assistant.deepseek.time.sleep", lambda _delay: None)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, text="invalid key", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = DeepSeekClient(DeepSeekConfig(api_key="test-key"), http_client=http_client)
        with pytest.raises(DeepSeekError, match="401"):
            client.answer("什么是 RAG？", AnswerStyle(), [])

    assert attempts == 1


def test_deepseek_does_not_replay_visible_stream_after_early_eof(monkeypatch) -> None:
    attempts = 0
    deltas: list[str] = []
    monkeypatch.setattr("interview_assistant.deepseek.time.sleep", lambda _delay: None)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"半段"}}]}\n\n',
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = DeepSeekClient(DeepSeekConfig(api_key="test-key"), http_client=http_client)
        with pytest.raises(DeepSeekError, match="网络连接异常"):
            client.answer("什么是 RAG？", AnswerStyle(), [], on_delta=deltas.append)

    assert attempts == 1
    assert deltas == ["半段"]


def test_deepseek_falls_back_from_direct_to_environment_proxy(monkeypatch) -> None:
    routes: list[bool] = []
    request = httpx.Request("POST", "https://example.test/chat/completions")

    class FakeClient:
        def __init__(self, **kwargs) -> None:
            routes.append(bool(kwargs["trust_env"]))

        def post(self, url, json):
            if len(routes) == 1:
                raise httpx.ConnectError("TLS tunnel failed", request=request)
            return httpx.Response(
                200,
                request=request,
                json={"choices": [{"message": {"content": "直连恢复"}}]},
            )

        def close(self):
            pass

    monkeypatch.setattr("interview_assistant.deepseek.httpx.Client", FakeClient)
    monkeypatch.setattr("interview_assistant.deepseek.time.sleep", lambda _delay: None)
    client = DeepSeekClient(
        DeepSeekConfig(api_key="test-key", base_url="https://example.test")
    )

    assert client.answer("什么是 RAG？", AnswerStyle(), []) == "直连恢复"
    assert routes == [False, True]


def test_deepseek_refreshes_stale_tls_connection_on_same_route(monkeypatch) -> None:
    routes: list[bool] = []
    request = httpx.Request("POST", "https://example.test/chat/completions")

    class FakeClient:
        def __init__(self, **kwargs) -> None:
            routes.append(bool(kwargs["trust_env"]))

        def post(self, url, json):
            if len(routes) == 1:
                raise httpx.ReadError(
                    "SSLV3_ALERT_BAD_RECORD_MAC",
                    request=request,
                )
            return httpx.Response(
                200,
                request=request,
                json={"choices": [{"message": {"content": "新连接恢复"}}]},
            )

        def close(self):
            pass

    monkeypatch.setattr("interview_assistant.deepseek.httpx.Client", FakeClient)
    monkeypatch.setattr("interview_assistant.deepseek.time.sleep", lambda _delay: None)
    client = DeepSeekClient(
        DeepSeekConfig(api_key="test-key", base_url="https://example.test")
    )

    assert client.answer("什么是 RAG？", AnswerStyle(), []) == "新连接恢复"
    assert routes == [False, False]


def test_deepseek_uses_windows_native_fallback_after_openssl_routes_fail(
    monkeypatch,
) -> None:
    attempts = 0
    request = httpx.Request("POST", "https://example.test/chat/completions")

    class BrokenClient:
        def __init__(self, **kwargs) -> None:
            pass

        def post(self, url, json):
            nonlocal attempts
            attempts += 1
            raise httpx.ReadError(
                "SSLV3_ALERT_BAD_RECORD_MAC",
                request=request,
            )

        def close(self):
            pass

    native_calls: list[tuple[str, bool]] = []

    def native_answer(self, url, payload, on_delta=None):
        native_calls.append((url, bool(payload["stream"])))
        return "原生通道恢复"

    monkeypatch.setattr("interview_assistant.deepseek.httpx.Client", BrokenClient)
    monkeypatch.setattr("interview_assistant.deepseek.time.sleep", lambda _delay: None)
    monkeypatch.setattr(
        "interview_assistant.deepseek._windows_native_curl_available",
        lambda: True,
    )
    monkeypatch.setattr(DeepSeekClient, "_answer_with_windows_curl", native_answer)
    client = DeepSeekClient(
        DeepSeekConfig(api_key="test-key", base_url="https://example.test")
    )

    assert client.answer("什么是 RAG？", AnswerStyle(), []) == "原生通道恢复"
    assert attempts == 3
    assert native_calls == [("https://example.test/chat/completions", False)]


def test_windows_native_fallback_streams_without_key_in_process_args(monkeypatch) -> None:
    class CapturedInput(io.StringIO):
        def close(self) -> None:
            self.was_closed = True

    class FakeProcess:
        def __init__(self) -> None:
            self.stdin = CapturedInput()
            self.stdout = io.StringIO(
                'data: {"choices":[{"delta":{"content":"恢复"},"finish_reason":null}]}\n'
                'data: {"choices":[{"delta":{"content":"成功"},"finish_reason":"stop"}]}\n'
                "data: [DONE]\n"
                "__INTERVIEW_ASSISTANT_HTTP_STATUS__=200\n"
            )
            self.stderr = io.StringIO("")

        def wait(self):
            return 0

        def kill(self):
            pass

    process = FakeProcess()
    process_args: list[str] = []

    def fake_popen(args, **kwargs):
        process_args.extend(args)
        return process

    monkeypatch.setattr("interview_assistant.deepseek.subprocess.Popen", fake_popen)
    client = DeepSeekClient(
        DeepSeekConfig(api_key="secret-test-key", base_url="https://example.test")
    )
    deltas: list[str] = []
    answer = client._answer_with_windows_curl(
        "https://example.test/chat/completions",
        {"model": "test", "messages": [], "stream": True},
        on_delta=deltas.append,
    )

    assert answer == "恢复成功"
    assert deltas == ["恢复", "成功"]
    assert process_args == ["curl.exe", "--config", "-"]
    assert "secret-test-key" not in " ".join(process_args)
    assert "Authorization: Bearer secret-test-key" in process.stdin.getvalue()
