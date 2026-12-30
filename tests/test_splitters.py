"""回归测试：结构化切分不能丢弃第一个边界之前的前言。

未安装 LangChain 时用最小替身运行，使本测试不依赖完整依赖栈；
已安装时走真实的 Document 与递归切分器。
"""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from langchain_core.documents import Document
    import langchain_text_splitters  # noqa: F401
except ModuleNotFoundError:
    core = types.ModuleType("langchain_core")
    documents = types.ModuleType("langchain_core.documents")

    class Document:  # noqa: D101 - 仅供无依赖环境运行本测试
        def __init__(self, page_content, *, metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}

    documents.Document = Document
    core.documents = documents
    sys.modules["langchain_core"] = core
    sys.modules["langchain_core.documents"] = documents

    splitters_mod = types.ModuleType("langchain_text_splitters")

    class _Recursive:
        def __init__(self, chunk_size, chunk_overlap, separators):
            self.chunk_size = chunk_size

        def create_documents(self, texts, metadatas):
            # 固定窗口切分且不丢内容，贴近真实递归切分器的核心保证
            out = []
            for t, m in zip(texts, metadatas):
                for i in range(0, len(t), self.chunk_size):
                    out.append(Document(page_content=t[i:i + self.chunk_size],
                                        metadata=dict(m)))
            return out

    splitters_mod.RecursiveCharacterTextSplitter = _Recursive
    sys.modules["langchain_text_splitters"] = splitters_mod

from splitters import MarkdownHeadingSplitter, RegexBoundarySplitter  # noqa: E402


class PreambleTest(unittest.TestCase):
    def test_markdown_keeps_preamble(self):
        text = "# 标题\n重要前言。\n\n## 第一节\n正文一\n\n## 第二节\n正文二\n"
        chunks = MarkdownHeadingSplitter(heading_level=2).split_documents(
            [Document(page_content=text, metadata={"source": "a.md"})])
        self.assertIn("重要前言", chunks[0].page_content)
        self.assertEqual(chunks[0].metadata["source"], "a.md")
        self.assertEqual([c.metadata["section_title"] for c in chunks[1:]],
                         ["第一节", "第二节"])

    def test_markdown_subsplit_keeps_section_intro(self):
        text = ("## 大节\n大节引言不应丢失。\n### 子一\n" + "甲" * 50
                + "\n### 子二\n" + "乙" * 50)
        chunks = MarkdownHeadingSplitter(
            heading_level=2, chunk_size=60).split_documents(
            [Document(page_content=text, metadata={})])
        self.assertIn("大节引言不应丢失", chunks[0].page_content)

    def test_regex_keeps_preamble(self):
        text = "前言：本文说明范围。\n1.1 背景\n内容一\n1.2 方法\n内容二\n"
        chunks = RegexBoundarySplitter(r"\d+\.\d+\s+[^\n]+").split_documents(
            [Document(page_content=text, metadata={})])
        self.assertIn("本文说明范围", chunks[0].page_content)
        self.assertEqual(len(chunks), 3)

    def test_long_preamble_preserves_all_content(self):
        preamble = "前言开始" + "甲" * 200 + "前言结束"
        text = preamble + "\n## 第一节\n正文"
        chunks = MarkdownHeadingSplitter(
            heading_level=2, chunk_size=60, chunk_overlap=0).split_documents(
            [Document(page_content=text, metadata={"source": "a.md"})])
        intro = chunks[:-1]
        self.assertGreater(len(intro), 1)
        self.assertEqual("".join(c.page_content for c in intro), preamble)
        self.assertTrue(all(c.metadata["source"] == "a.md" for c in intro))

    def test_no_preamble_no_empty_chunk(self):
        text = "## 第一节\n正文\n\n## 第二节\n正文\n"
        chunks = MarkdownHeadingSplitter(heading_level=2).split_documents(
            [Document(page_content=text, metadata={})])
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(c.page_content.strip() for c in chunks))


if __name__ == "__main__":
    unittest.main()
