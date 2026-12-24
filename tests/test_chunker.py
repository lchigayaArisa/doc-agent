from docagent.chunker import chunk_document, collect_files


def test_markdown_按标题切块并带元数据():
    text = "# 第一章 入门\n\n第一段内容。\n\n## 1.1 小节\n\n第二段内容。\n"
    chunks = chunk_document(text, source="a.md")

    assert len(chunks) == 2
    assert chunks[0].chapter == "# 第一章 入门"
    assert chunks[0].section == ""
    assert "第一段内容" in chunks[0].text
    assert chunks[1].section == "## 1.1 小节"
    assert "第二段内容" in chunks[1].text
    assert chunks[0].citation == "a.md > # 第一章 入门"


def test_纯文本识别章节与数字小节():
    text = (
        "第 3 章 上下文工程\n"
        "\n"
        "3.2.1 分块与嵌入\n"
        "这里讲分块策略。\n"
    )
    chunks = chunk_document(text, source="book.txt")

    assert len(chunks) == 1
    assert chunks[0].chapter == "第 3 章 上下文工程"
    assert chunks[0].section == "3.2.1 分块与嵌入"


def test_目录点线行会被跳过():
    text = (
        "目录\n"
        "1.1 现代 Agent . . . . . . . . . . . . . . . 6\n"
        "\n"
        "1.1 现代 Agent\n"
        "正文开始了。\n"
    )
    chunks = chunk_document(text, source="book.txt")

    assert len(chunks) == 1
    assert chunks[0].section == "1.1 现代 Agent"
    assert "正文开始了" in chunks[0].text


def test_正文里的年份不会被误判成小节标题():
    text = "1.1 背景\n2026 年 12 月 8 日发布的版本。\n"
    chunks = chunk_document(text, source="book.txt")

    assert len(chunks) == 1
    assert chunks[0].section == "1.1 背景"
    assert "2026 年 12 月 8 日" in chunks[0].text


def test_超长段落按句号拆分且不超过上限():
    text = "3.1 小节\n" + "这是一句话。" * 400
    chunks = chunk_document(text, source="long.txt", target=300, max_chars=300)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 300 for chunk in chunks)


def test_块长度接近目标值():
    text = "1.1 小节\n" + "\n\n".join("第%d段内容，讲一个具体的点。" % i for i in range(300))
    chunks = chunk_document(text, source="x.txt", target=200)

    assert len(chunks) > 5
    assert all(len(chunk.text) <= 200 for chunk in chunks)


def test_collect_files_展开目录(tmp_path):
    (tmp_path / "a.md").write_text("# 标题\n内容", encoding="utf-8")
    (tmp_path / "b.txt").write_text("第 1 章 开始\n内容", encoding="utf-8")
    (tmp_path / "ignore.pdf").write_bytes(b"%PDF-1.4")

    files = collect_files([str(tmp_path)])

    assert [path.name for path in files] == ["a.md", "b.txt"]


def test_带页码的目录行不会被当成章节标题():
    text = (
        "第 10 章 多 Agent 协作\t283\n"
        "\n"
        "1.1 小节\n"
        "正文内容在这里，长度足够通过过滤。\n"
    )
    chunks = chunk_document(text, source="book.txt")

    assert len(chunks) == 1
    assert chunks[0].chapter == ""
    assert chunks[0].section == "1.1 小节"


def test_封面与目录内容被丢弃():
    text = (
        "书名\n"
        "作者 著\n"
        "目录\n"
        "\n"
        "1.1 小节\n"
        "正文内容在这里，长度足够通过过滤。\n"
    )
    chunks = chunk_document(text, source="book.txt")

    assert len(chunks) == 1
    assert "书名" not in chunks[0].text
    assert "正文内容在这里" in chunks[0].text


def test_正文里以第四章开头的长句不算章节标题():
    text = "1.1 小节\n第四章（工具）讨论 Agent 怎样获取观测、执行行动并请求协作，还讲了工具分类与接口设计。\n"
    chunks = chunk_document(text, source="book.txt")

    assert len(chunks) == 1
    assert chunks[0].chapter == ""
    assert chunks[0].section == "1.1 小节"


def test_整篇没有标题时照常切():
    text = "第一段纯散文，没有任何标题。\n\n第二段纯散文，也没有标题。\n"
    chunks = chunk_document(text, source="plain.txt")

    assert len(chunks) == 1
    assert "第一段纯散文" in chunks[0].text
    assert "第二段纯散文" in chunks[0].text
