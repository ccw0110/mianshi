from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from interview_assistant.knowledge import KnowledgeBase  # noqa: E402


SMOKE_QUERIES = (
    "请做一下自我介绍",
    "为什么从上一家公司离职？",
    "第一个项目为什么使用多 Agent？",
    "玛氏项目的材料识别为什么要用 OCR？",
    "陕重汽器件选型为什么先分类再选 Schema？",
    "BOM 变更影响为什么不能交给大模型推理？",
    "两个学生同时抢答时怎么保证只有一个成功？",
    "天合光能项目 88% 的准确率是怎么计算的？",
    "南京长安项目的 265 条责任项是什么？",
    "Windchill 升级迁移怎么保证数据不丢？",
    "数据不能出域时 Embedding 和 Rerank 怎么部署？",
)


def _retrieve(knowledge: KnowledgeBase, query: str):
    match = knowledge.match_project_topic(query)
    if match is None:
        match = knowledge.resolve_project_ordinal(query)
    if match is not None:
        return knowledge.search_topic(match.topic, query, top_k=4)
    return knowledge.search(query, top_k=3)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="从规范化面试知识库 Markdown 重建本地 BM25 父子索引。"
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "data" / "面试知识库.md",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=PROJECT_ROOT / "data" / "knowledge_index.json",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="构建后运行一组不调用模型的本地检索冒烟问题。",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    index = args.index.resolve()
    if not source.is_file():
        parser.error(f"知识库文件不存在：{source}")

    text = source.read_text(encoding="utf-8")
    knowledge = KnowledgeBase(index)
    chunk_count = knowledge.replace_documents([(source.name, text)])

    print(f"索引文件：{index}")
    print(f"知识片段：{chunk_count}")
    print(f"项目话题：{len(knowledge.project_topics)}")
    for topic in knowledge.project_topics:
        print(
            f"  {topic.display_order:02d}. {topic.name} "
            f"({len(topic.references)} 个项目片段)"
        )

    if args.evaluate:
        print("\n检索冒烟测试：")
        for query in SMOKE_QUERIES:
            results = _retrieve(knowledge, query)
            labels = [
                f"{result.chunk.parent} > {result.chunk.section} [{result.score:.2f}]"
                for result in results
            ]
            print(f"- {query}")
            print("  " + " | ".join(labels))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
