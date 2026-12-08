from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ENV_PATH = Path(
    os.getenv("INTERVIEW_ASSISTANT_ENV_PATH", "").strip()
    or Path(__file__).resolve().parent.parent / ".env"
)
load_dotenv(ENV_PATH, override=True)


@dataclass(frozen=True)
class DeepSeekConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    timeout_seconds: float = 60.0

    @classmethod
    def from_env(cls) -> "DeepSeekConfig":
        return cls(
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        )


@dataclass(frozen=True)
class AnswerStyle:
    preset: str = "真诚口语化"
    target_seconds: int = 60
    custom_instruction: str = ""
    language: str = "中文"
    domain: str = "AI / 大模型"


STYLE_PROMPTS = {
    "专业简洁": "先给结论，再给2到3个关键依据；表达自然、专业，不堆术语。",
    "STAR 行为面试": "优先使用STAR结构：情境、任务、行动、结果，并尽可能量化结果。",
    "技术深挖": "说明技术选择、关键实现、取舍、故障处理和可验证结果。",
    "管理者视角": "突出目标拆解、协作推进、风险管理、业务结果和复盘。",
    "真诚口语化": "像候选人现场思考后自然作答，避免书面腔和过度包装。",
}


DOMAIN_PROFILES = {
    "通用": {
        "instruction": "准确理解题意，按问题本身选择最合适的回答角度。",
        "hotwords": "",
    },
    "AI / 大模型": {
        "instruction": "相关问题优先从大模型应用、RAG、Agent、提示词工程、模型评测、幻觉治理、数据与工程落地角度回答，并说明效果、延迟、成本和可靠性的取舍。",
        "hotwords": "AI 人工智能 大模型 LLM Transformer RAG GraphRAG Agent 智能体 工具调用 Tool Prompt 提示词 Embedding BM25 向量数据库 Milvus FAISS Qdrant Chroma LangChain LangGraph DeepSeek 微调 LoRA SFT RLHF MCP 多模态 推理 幻觉 召回率 准确率 评测",
    },
    "后端开发": {
        "instruction": "相关问题优先从系统设计、接口、数据库、缓存、消息队列、并发、稳定性、可观测性和性能取舍角度回答。",
        "hotwords": "Java Python Go Spring Boot FastAPI Redis MySQL PostgreSQL Kafka RocketMQ 微服务 分布式 高并发 缓存 数据库 消息队列 可观测性",
    },
    "前端开发": {
        "instruction": "相关问题优先从用户体验、组件设计、状态管理、性能、工程化、可访问性和跨端兼容角度回答。",
        "hotwords": "JavaScript TypeScript React Vue Next.js Vite Webpack 前端 组件 状态管理 性能优化 微前端 跨端",
    },
    "数据 / 算法": {
        "instruction": "相关问题优先从数据质量、特征、算法选择、实验设计、指标、误差分析、部署监控和业务价值角度回答。",
        "hotwords": "机器学习 深度学习 数据分析 特征工程 A/B测试 准确率 召回率 F1 AUC 过拟合 欠拟合 PyTorch TensorFlow SQL",
    },
    "产品 / 项目管理": {
        "instruction": "相关问题优先从用户价值、目标拆解、优先级、资源协调、风险管理、数据指标和复盘角度回答。",
        "hotwords": "产品需求 PRD 用户研究 项目管理 OKR KPI 优先级 里程碑 风险管理 跨团队协作 数据指标 复盘",
    },
    "自定义": {
        "instruction": "围绕用户指定的专业领域选择术语、案例结构和分析角度。",
        "hotwords": "",
    },
}


def domain_instruction(domain: str) -> str:
    profile = DOMAIN_PROFILES.get(domain)
    if profile:
        return profile["instruction"]
    return f"围绕“{domain}”领域选择专业知识、术语和分析角度，但不得偏离题意。"


def domain_hotwords(domain: str) -> str:
    profile = DOMAIN_PROFILES.get(domain)
    if profile:
        return profile["hotwords"]
    return domain
