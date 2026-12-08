from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time

import httpx

from .config import (
    AnswerStyle,
    DeepSeekConfig,
    STYLE_PROMPTS,
    domain_hotwords,
    domain_instruction,
)
from .knowledge import SearchResult


logger = logging.getLogger(__name__)


class DeepSeekError(RuntimeError):
    pass


_RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
_MAX_REQUEST_ATTEMPTS = 3
_KEEPALIVE_EXPIRY_SECONDS = 25.0
_CURL_STATUS_MARKER = "__INTERVIEW_ASSISTANT_HTTP_STATUS__="


def _looks_like_stale_tls_connection(exc: httpx.TransportError) -> bool:
    """Identify failures that are often fixed by rebuilding the same route."""
    detail = re.sub(r"[_-]+", " ", str(exc).lower())
    markers = (
        "bad record mac",
        "decryption failed",
        "server disconnected",
        "connection reset",
        "winerror 10054",
        "unexpected eof",
        "stream ended",
    )
    return any(marker in detail for marker in markers)


def _windows_native_curl_available() -> bool:
    """Use Windows Schannel only as an emergency alternative to OpenSSL."""
    return os.name == "nt" and shutil.which("curl.exe") is not None


def _curl_config_escape(value: str) -> str:
    """Quote a value for curl's stdin config without exposing secrets in argv."""
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
    """Use a short bounded backoff; failures recover without stalling an interview."""
    if response is not None:
        retry_after = response.headers.get("Retry-After", "").strip()
        try:
            return min(1.5, max(0.0, float(retry_after)))
        except ValueError:
            pass
    return (0.15, 0.4, 0.8)[min(attempt, 2)]


_COMPARISON_MARKERS = ("区别", "对比", "相比", "比较", "优缺点", "选哪个", "哪个好", "有什么不同")
_CODING_COMMAND_RE = re.compile(
    r"(手写|写(?:一个|一下|段)?|代码实现|编程实现|实现(?:一个|一下)?|补全代码|"
    r"用(?:python|java|c\+\+|go|sql).{0,10}(?:写|实现))"
)
_CODING_TOPIC_RE = re.compile(
    r"(反转链表|两数之和|二叉树|二分查找|动态规划|回溯|滑动窗口|"
    r"lru|lfu|topk|排序算法|算法题|sql题|链表环|最长子序列|岛屿数量)"
)
_SYSTEM_DESIGN_RE = re.compile(
    r"(系统设计|架构设计|设计(?:一个|一套).{0,24}(?:系统|平台|服务|架构|链路|限流器)|"
    r"百万qps|高并发.{0,12}(?:系统|架构|场景)|秒杀系统|短链系统|"
    r"分布式.{0,12}(?:系统|架构|设计)|缓存架构|消息系统)"
)


def _compact_question(question: str) -> str:
    return re.sub(r"\s+", "", question.lower()).strip()


def classify_question(question: str) -> str:
    """Classify by the answer shape needed during an interview.

    The labels deliberately describe response strategies rather than academic
    taxonomies.  In particular, candidate/HR questions must not fall into the
    old ``definition`` bucket merely because they end in “是什么”.
    """
    text = _compact_question(question)
    candidate_markers = (
        "自我介绍", "介绍一下自己", "你的优势", "你的优点", "你的缺点", "你的不足",
        "核心技能", "职业规划", "为什么离职", "离职原因", "空窗期", "薪资", "期望待遇",
        "为什么选择我们", "为什么来我们", "为什么应聘", "为什么录用你", "到岗时间",
        "什么时候到岗", "个人定位", "未来规划",
    )
    if any(marker in text for marker in candidate_markers):
        return "candidate_profile"

    behavioral_markers = (
        "冲突", "失败", "压力", "挫折", "分歧", "说服", "推动", "协作", "领导力",
        "最困难", "最大挑战", "犯过的错", "复盘一次", "如何处理同事", "如何应对",
    )
    if any(marker in text for marker in behavioral_markers):
        return "behavioral_hr"

    if _CODING_COMMAND_RE.search(text):
        return "coding"
    if _SYSTEM_DESIGN_RE.search(text):
        return "system_design"

    comparison = any(marker in text for marker in _COMPARISON_MARKERS)
    multi_project_cue = comparison or any(
        marker in text
        for marker in ("分别", "两个项目", "几个项目", "这些项目", "各自项目")
    )
    ordinal_projects = re.findall(r"第[一二三四五六七八九十\d]+个?项目", text)
    if multi_project_cue and (
        text.count("项目") >= 2
        or len(set(ordinal_projects)) >= 2
        or any(marker in text for marker in ("两个项目", "几个项目", "这些项目"))
    ):
        return "multi_project"

    experience_markers = (
        "项目", "经历", "简历", "做过", "负责", "遇到过", "实际使用", "实践过",
        "怎么解决", "如何解决", "成果", "复盘", "线上效果", "落地了吗", "上线了吗",
    )
    if any(marker in text for marker in experience_markers):
        return "experience"
    if comparison:
        return "comparison"
    if re.search(r"(什么是|是什么|指什么|干什么的|有什么用|解释一下|介绍一下.{0,12}(概念|原理)|whatis)", text):
        return "definition"
    if _CODING_TOPIC_RE.fullmatch(text.rstrip("?？。！!")):
        return "coding"
    return "general"


def should_use_resume(question: str) -> bool:
    return classify_question(question) in {
        "experience",
        "candidate_profile",
        "behavioral_hr",
        "multi_project",
    }


def looks_like_interview_prompt(text: str) -> bool:
    """Reject incidental speech while preserving common interview question forms."""
    compact = _compact_question(text)
    content = re.sub(r"[^a-z0-9\u4e00-\u9fff?？]", "", compact)
    plain = content.rstrip("?？")
    if not plain or plain in {"嗯", "啊", "哦", "好", "好的", "行", "可以", "谢谢", "没事"}:
        return False
    if compact.endswith(("?", "？", "吗", "呢", "么")) and len(plain) >= 2:
        return True
    chinese_markers = (
        "什么", "怎么", "如何", "为何", "为什么", "是否", "能否", "可以", "请",
        "介绍", "解释", "说说", "讲讲", "聊聊", "谈谈", "分析", "区别", "对比",
        "理解", "看法", "设计", "实现", "优化", "排查", "解决", "经历", "项目",
        "优缺点", "原理", "作用", "流程", "场景", "选型", "架构", "机制", "参数",
        "自我介绍", "举例", "为什么",
        "手写", "代码", "编程", "薪资", "优势", "缺点", "职业规划", "离职",
        "到岗", "空窗", "挑战", "冲突", "失败", "量化", "上线", "落地",
    )
    english_markers = (
        "what", "why", "how", "which", "when", "where", "explain", "describe",
        "introduce", "compare", "design", "implement", "tellme", "couldyou", "canyou",
    )
    if any(marker in compact for marker in chinese_markers + english_markers):
        return True
    # Interviewers commonly state terse prompts without a question mark, e.g.
    # “反转链表”, “JVM 内存模型” or “TCP 三次握手”.  Keep this list focused on
    # technical vocabulary so ordinary room conversation is still rejected.
    technical_prompt = re.search(
        r"(jvm|gc|tcp|udp|http|https|redis|mysql|sql|kafka|spring|python|java|"
        r"rag|agent|llm|transformer|docker|k8s|linux|git|gil|并发|线程|进程|"
        r"索引|事务|锁|缓存|网络|内存|模型|算法|链表|二叉树|排序|复杂度|"
        r"一致性|分布式|微服务|消息队列|向量库)",
        compact,
    )
    return bool(
        len(plain) >= 2
        and (technical_prompt or _CODING_TOPIC_RE.fullmatch(plain))
    )


def _answer_scope(question: str, target_seconds: int) -> tuple[int, str]:
    mode = classify_question(question)
    if mode == "definition":
        return min(target_seconds, 30), "先用一句话准确定义，再讲2个核心特点；最多补充1个典型使用场景。不要主动扩展选型、项目经历或无关技术栈。"
    if mode == "comparison":
        return min(target_seconds, 45), "直接按2到3个关键维度对比，最后给出简短适用场景；不要展开无关背景。"
    if mode == "coding":
        return min(target_seconds, 90), "先确认关键约束并给出核心思路，再说明时间和空间复杂度、关键边界；题目要求手写时给出简洁可运行代码。"
    if mode == "system_design":
        return min(target_seconds, 90), "先给总体方案，再按规模假设、核心链路、数据与一致性、可用性和关键取舍展开；只覆盖决定性的设计点。"
    if mode == "candidate_profile":
        return min(target_seconds, 60), "优先依据候选人资料，先直接回应，再给最多两个能支撑结论的事实；不要把岗位期待说成已经发生的经历。"
    if mode == "behavioral_hr":
        return min(target_seconds, 90), "用精简 STAR 结构讲一件真实经历，重点说明个人行动、取舍和结果；没有资料支撑的细节不能补造。"
    if mode == "multi_project":
        return min(target_seconds, 90), "分别基于各项目资料，按相同的2到3个维度比较；项目事实不得串用，最后给出一句总结。"
    if mode == "experience":
        return target_seconds, "围绕候选人的真实经历回答，优先交代问题、行动、关键取舍和结果。"
    return min(target_seconds, 60), "紧扣问题给出结论和必要依据；没有被问到的知识点不要主动展开。"


def answer_token_limit(question: str, target_seconds: int) -> int:
    """Cap long tails without squeezing normal Chinese spoken answers."""
    effective_seconds, _ = _answer_scope(question, target_seconds)
    return max(256, min(1200, effective_seconds * 12))


def build_messages(
    question: str,
    style: AnswerStyle,
    references: list[SearchResult],
    conversation: list[tuple[str, str]] | None = None,
    context_anchor: str = "",
) -> list[dict[str, str]]:
    reference_text = "\n\n".join(
        f"[简历资料 {index}｜{item.chunk.source}]\n{item.chunk.text}"
        for index, item in enumerate(references, start=1)
    )
    if not reference_text:
        reference_text = (
            "（本题没有直接匹配的简历片段；优先承接上一轮问答，"
            "否则使用通用专业知识直接作答。）"
        )

    preset_instruction = STYLE_PROMPTS.get(style.preset, STYLE_PROMPTS["专业简洁"])
    field_instruction = domain_instruction(style.domain)
    field_terms = domain_hotwords(style.domain).strip() or "无固定术语表"
    effective_seconds, scope_instruction = _answer_scope(question, style.target_seconds)
    if not references and classify_question(question) in {
        "candidate_profile",
        "behavioral_hr",
        "experience",
    }:
        scope_instruction = (
            "优先承接上一轮已经出现的候选人事实；如果上下文也没有可核实的个人经历，"
            "直接回答处理思路、判断依据和会采取的行动，用“我会/我的思路是”表达，"
            "不得为了凑成经历而编造项目、职责、数字或成果。"
        )
    if context_anchor:
        followup_instruction = (
            f"最近一轮所属的上下文锚点是：{context_anchor}。"
            "先结合上一轮问答判断当前题是否省略了主语、宾语或被追问的方面；"
            "如果省略，必须沿用这个锚点中的方案、对象和术语含义。"
            "如果当前题已经完整说明了另一个对象，则以当前题为准，不得强行套用锚点。"
            "同名词必须沿用上文语义，例如上文是 Python 集合，set 就不能擅自改成 Redis SET/SETNX。"
            "承接上文时，项目事实仍必须以简历资料为准；不得为了保持连贯而补造技术、指标或职责。"
            "如果承接的资料中同时出现多个项目，只能使用上述主语对应项目的事实，其他项目不得当作当前项目。"
        )
    elif conversation:
        followup_instruction = (
            "最近一轮问答已作为语境提供。先判断当前问题是否省略了主语、宾语或被追问的方面："
            "如果省略，就沿用最近一轮中最明确的对象和术语含义；如果当前问题本身已完整说明对象，"
            "或明确切换了话题，就只回答当前问题。不得把旧项目的事实带入一个无关的新问题。"
        )
    else:
        followup_instruction = "当前没有可用的最近问答，请按题目本身独立作答。"
    system_prompt = f"""你是候选人的实时面试答题助手。请生成候选人可以直接说出口的答案。

要求：
1. 使用{style.language}，本题控制在约 {effective_seconds} 秒口述长度；这是上限，不需要为了凑时长扩写。
2. {preset_instruction}
3. 只在简历资料确实相关时使用；不得编造候选人经历、指标、公司或项目细节。
4. 没有直接命中资料也必须及时给出可说的答案：优先使用上一轮上下文和已有资料，否则给出有能力感的通用专业回答。不要先说“未检索到”“资料不足”或要求面试官重问；涉及无法核实的个人经历、数字和成果时，用“我会/我的思路是”表达，不能假装亲历。
5. 不复述题目，不写“答案如下”，不使用 Markdown 标题；直接输出口语化答案。不得描写“候选人停顿、思考、回忆”等舞台动作。
6. 自定义要求：{style.custom_instruction or '无'}
7. 专业领域：{style.domain}。{field_instruction}
8. 领域设置只用于帮助理解术语，不是必须逐项提及的知识清单；不能为了贴合领域而曲解问题或编造项目经历。
9. 本题回答边界：{scope_instruction}
10. 严格回答面试官当前问的内容。除非问题明确要求，否则不要主动谈个人项目、技术选型、延伸概念或行业背景。
11. 用户消息可能来自语音识别。当前领域常见术语：{field_terms}。请结合领域和上下文在内部纠正明显的技术专名错误；陌生缩写不能被编造成新概念。不确定时，用一句“如果您指的是……”说明最可能的理解后继续作答。
12. 连续面试上下文：{followup_instruction}
13. 第一句必须完整、可以独立说出口，并直接回答面试官最核心的问题；随后最多用3个短段落展开，每段只表达一个要点。不要让首句依赖尚未生成的后文才能成立。

可用简历资料：
{reference_text}"""
    messages = [{"role": "system", "content": system_prompt}]
    for previous_question, previous_answer in conversation or []:
        messages.extend(
            [
                {"role": "user", "content": previous_question},
                {"role": "assistant", "content": previous_answer},
            ]
        )
    messages.append({"role": "user", "content": question.strip()})
    return messages


class DeepSeekClient:
    def __init__(self, config: DeepSeekConfig, http_client: httpx.Client | None = None) -> None:
        if not config.api_key.strip():
            raise ValueError("请先填写 DeepSeek API Key")
        self.config = config
        self._owns_http_client = http_client is None
        self._http = http_client
        # DeepSeek is reachable directly in the normal deployment region. Start
        # without inherited proxy variables so a closed VPN cannot leave the app
        # pointing at a dead loopback proxy. A proxy remains an automatic fallback.
        self._direct_connection = True

    def _http_client(self) -> httpx.Client:
        if self._http is None:
            timeout = max(5.0, float(self.config.timeout_seconds))
            # Keep the configured budget across up to three attempts. Streaming
            # reads reset this timer whenever a token arrives, so long answers
            # aren't cut off while a dead first-token request fails promptly.
            read_timeout = min(timeout, max(5.0, timeout / _MAX_REQUEST_ATTEMPTS))
            self._http = httpx.Client(
                timeout=httpx.Timeout(
                    timeout,
                    connect=min(timeout, 10.0),
                    read=read_timeout,
                    write=min(timeout, 15.0),
                    pool=min(timeout, 5.0),
                ),
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                limits=httpx.Limits(
                    max_connections=8,
                    max_keepalive_connections=4,
                    # Interview questions are usually tens of seconds apart. Do
                    # not reuse a TLS tunnel that may have survived a VPN/network
                    # switch; active back-to-back requests still keep their speed.
                    keepalive_expiry=_KEEPALIVE_EXPIRY_SECONDS,
                ),
                # Direct is preferred. If it really cannot connect, answer()
                # automatically tries the user's HTTP(S) proxy environment.
                trust_env=not self._direct_connection,
            )
        return self._http

    def close(self) -> None:
        if self._owns_http_client and self._http is not None:
            try:
                self._http.close()
            except Exception:
                logger.exception("Failed to close the DeepSeek HTTP client")
            finally:
                self._http = None

    def _reset_owned_http_client(self) -> None:
        """Discard a pooled connection after a recoverable transport failure."""
        if self._owns_http_client and self._http is not None:
            try:
                self._http.close()
            except Exception:
                logger.exception("Failed to discard a broken DeepSeek HTTP client")
            finally:
                self._http = None

    def answer(
        self,
        question: str,
        style: AnswerStyle,
        references: list[SearchResult],
        on_delta=None,
        conversation: list[tuple[str, str]] | None = None,
        context_anchor: str = "",
    ) -> str:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": build_messages(
                question,
                style,
                references,
                conversation=conversation,
                context_anchor=context_anchor,
            ),
            "thinking": {"type": "disabled"},
            "temperature": 0.45,
            "stream": on_delta is not None,
            "max_tokens": answer_token_limit(question, style.target_seconds),
        }
        emitted_delta = False
        refreshed_current_route = False

        def tracked_delta(delta: str) -> None:
            nonlocal emitted_delta
            emitted_delta = True
            on_delta(delta)

        for attempt in range(_MAX_REQUEST_ATTEMPTS):
            try:
                client = self._http_client()
                if on_delta is not None:
                    return self._stream_answer(client, url, payload, tracked_delta)
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("响应中没有可用答案")
                return content.strip()
            except httpx.HTTPStatusError as exc:
                can_retry = (
                    attempt + 1 < _MAX_REQUEST_ATTEMPTS
                    and not emitted_delta
                    and exc.response.status_code in _RETRYABLE_STATUS_CODES
                )
                if can_retry:
                    logger.warning(
                        "DeepSeek returned retryable HTTP status %s (attempt %s/%s)",
                        exc.response.status_code,
                        attempt + 1,
                        _MAX_REQUEST_ATTEMPTS,
                    )
                    self._reset_owned_http_client()
                    time.sleep(_retry_delay(attempt, exc.response))
                    continue
                detail = exc.response.text[:500]
                raise DeepSeekError(f"DeepSeek 请求失败（{exc.response.status_code}）：{detail}") from exc
            except httpx.TransportError as exc:
                can_retry = attempt + 1 < _MAX_REQUEST_ATTEMPTS and not emitted_delta
                self._reset_owned_http_client()
                if can_retry:
                    refresh_same_route = (
                        self._owns_http_client
                        and not refreshed_current_route
                        and _looks_like_stale_tls_connection(exc)
                    )
                    if refresh_same_route:
                        # A corrupt pooled TLS record is commonly limited to one
                        # socket. Rebuild it on the same route before paying the
                        # cost/risk of switching to a VPN proxy.
                        refreshed_current_route = True
                    elif self._owns_http_client:
                        self._direct_connection = not self._direct_connection
                        refreshed_current_route = False
                    logger.warning(
                        "DeepSeek transport failed (attempt %s/%s); next route=%s%s: %s",
                        attempt + 1,
                        _MAX_REQUEST_ATTEMPTS,
                        "direct" if self._direct_connection else "environment-proxy",
                        " (fresh connection)" if refresh_same_route else "",
                        exc,
                    )
                    time.sleep(_retry_delay(attempt))
                    continue
                if (
                    not emitted_delta
                    and self._owns_http_client
                    and _windows_native_curl_available()
                ):
                    logger.warning(
                        "DeepSeek OpenSSL routes failed; trying Windows native TLS fallback: %s",
                        exc,
                    )
                    return self._answer_with_windows_curl(
                        url,
                        payload,
                        on_delta=on_delta,
                    )
                raise DeepSeekError(
                    "DeepSeek 网络连接异常，自动重连仍未恢复。"
                    "请重试；若频繁出现，请关闭 VPN/代理或杀毒软件的 HTTPS 扫描后再试。"
                    f"原始错误：{exc}"
                ) from exc
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
                if attempt + 1 < _MAX_REQUEST_ATTEMPTS and not emitted_delta:
                    logger.warning(
                        "DeepSeek response parse failed (attempt %s/%s): %s",
                        attempt + 1,
                        _MAX_REQUEST_ATTEMPTS,
                        exc,
                    )
                    self._reset_owned_http_client()
                    time.sleep(_retry_delay(attempt))
                    continue
                raise DeepSeekError(f"DeepSeek 响应异常：{exc}") from exc
            except httpx.HTTPError as exc:
                raise DeepSeekError(f"DeepSeek 响应异常：{exc}") from exc

        raise DeepSeekError("DeepSeek 网络连接异常")

    def _answer_with_windows_curl(self, url: str, payload: dict, on_delta=None) -> str:
        """Call DeepSeek through Windows curl/Schannel after OpenSSL corruption.

        The API key and request body are supplied through curl's stdin config so
        neither appears in the process command line or a temporary file.
        """
        timeout = max(8, int(round(float(self.config.timeout_seconds))))
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        config_lines = [
            f'url = "{_curl_config_escape(url)}"',
            'request = "POST"',
            'header = "Content-Type: application/json"',
            f'header = "Authorization: Bearer {_curl_config_escape(self.config.api_key)}"',
            f'data-binary = "{_curl_config_escape(body)}"',
            "silent",
            "show-error",
            "no-buffer",
            "http1.1",
            'noproxy = "*"',
            "connect-timeout = 5",
            f"max-time = {timeout}",
            f'write-out = "\\n{_CURL_STATUS_MARKER}%{{http_code}}\\n"',
            "",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            process = subprocess.Popen(
                ["curl.exe", "--config", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )
        except OSError as exc:
            raise DeepSeekError(f"Windows 原生网络通道启动失败：{exc}") from exc

        parts: list[str] = []
        response_lines: list[str] = []
        status_code = 0
        completed = False
        try:
            assert process.stdin is not None
            process.stdin.write("\n".join(config_lines))
            process.stdin.close()
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                if line.startswith(_CURL_STATUS_MARKER):
                    try:
                        status_code = int(line[len(_CURL_STATUS_MARKER):])
                    except ValueError:
                        status_code = 0
                    continue
                if payload.get("stream") and line.startswith("data:"):
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        completed = True
                        continue
                    if not raw:
                        continue
                    data = json.loads(raw)
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        completed = True
                    delta = choice.get("delta", {}).get("content") or ""
                    if delta:
                        parts.append(delta)
                        if on_delta is not None:
                            on_delta(delta)
                    continue
                response_lines.append(raw_line)
            assert process.stderr is not None
            stderr = process.stderr.read().strip()
            return_code = process.wait()
        except Exception:
            process.kill()
            process.wait()
            raise

        raw_response = "".join(response_lines).strip()
        if return_code != 0:
            raise DeepSeekError(
                "DeepSeek Windows 原生网络通道失败："
                + (stderr[:300] or f"curl exit {return_code}")
            )
        if status_code >= 400:
            raise DeepSeekError(
                f"DeepSeek 请求失败（{status_code}）：{raw_response[:500]}"
            )
        if status_code != 200:
            raise DeepSeekError(
                f"DeepSeek Windows 原生网络通道响应异常（HTTP {status_code or '未知'}）"
            )
        if payload.get("stream"):
            answer = "".join(parts).strip()
            if not completed:
                raise DeepSeekError("DeepSeek Windows 原生流式响应提前结束")
        else:
            try:
                data = json.loads(raw_response)
                answer = data["choices"][0]["message"]["content"].strip()
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise DeepSeekError(f"DeepSeek Windows 原生响应异常：{exc}") from exc
        if not answer:
            raise DeepSeekError("DeepSeek Windows 原生响应中没有可用答案")
        logger.info("DeepSeek answer recovered through Windows native TLS")
        return answer

    def _stream_answer(self, client, url: str, payload: dict, on_delta) -> str:
        parts: list[str] = []
        completed = False
        with client.stream(
            "POST",
            url,
            json=payload,
        ) as response:
            if response.is_error:
                response.read()
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    completed = True
                    break
                if not raw:
                    continue
                data = json.loads(raw)
                choices = data.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    completed = True
                delta = choice.get("delta", {}).get("content") or ""
                if delta:
                    parts.append(delta)
                    on_delta(delta)
        answer = "".join(parts).strip()
        if not completed:
            # A clean TCP EOF can still truncate an SSE response. Treat it like a
            # transport failure so answer() may retry only when nothing reached UI.
            raise httpx.RemoteProtocolError("DeepSeek 流式响应提前结束")
        if not answer:
            raise ValueError("流式响应中没有可用答案")
        return answer
