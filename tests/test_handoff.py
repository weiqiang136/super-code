"""test_handoff.py — 交接说明（/export /import）核心模块的测试。

覆盖：
- _slugify：中文保留、特殊字符替换、空值兜底、超长截断
- _compose / _parse：frontmatter 往返；值里含冒号（Windows 路径、ISO 时间）
- list_handoffs：目录不存在返回空、按 mtime 倒序
- _resolve：精确 stem、子串匹配、歧义报错、找不到报错
- build_import_message：边界标记与来源信息
- summarize_for_handoff：正常返回、空输出抛 EmptySummaryError、PTL 截断重试
- export_handoff：落盘带 frontmatter、空摘要绝不写文件
"""
import pytest

from features import handoff as handoff_mod
from features.compact import EmptySummaryError
from features.handoff import (
    Handoff,
    _compose,
    _parse,
    _resolve,
    _slugify,
    build_import_message,
    draft_handoff,
    export_handoff,
    list_handoffs,
    read_handoff,
    summarize_for_handoff,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, text: str):
        self.content = [{"type": "text", "text": text}]


class _FakeClient:
    """按顺序吐出预设响应；Exception 实例会被抛出。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.last_kwargs = None

    def create(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeResponse(item)


@pytest.fixture
def handoff_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff_mod, "HANDOFF_DIR", tmp_path)
    return tmp_path


# ---------------------------------------------------------------------------
# _slugify
# ---------------------------------------------------------------------------

def test_slugify_keeps_cjk():
    assert _slugify("金钥匙接口") == "金钥匙接口"


def test_slugify_replaces_specials():
    assert _slugify("ess api/v2: fix") == "ess-api-v2-fix"


def test_slugify_empty_falls_back():
    assert _slugify("") == "handoff"
    assert _slugify("///") == "handoff"


def test_slugify_truncates():
    assert len(_slugify("a" * 100)) == 40


# ---------------------------------------------------------------------------
# frontmatter
# ---------------------------------------------------------------------------

def test_compose_parse_roundtrip_preserves_colons():
    meta = {
        "source_dir": "D:\\proj\\ess",
        "exported_at": "2026-11-05T14:30:00",
    }
    text = _compose(meta, "## 正文\n内容")

    parsed, body = _parse(text)

    assert parsed["source_dir"] == "D:\\proj\\ess"
    assert parsed["exported_at"] == "2026-11-05T14:30:00"
    assert body.strip() == "## 正文\n内容"


def test_parse_without_frontmatter_returns_whole_text():
    meta, body = _parse("just a body")
    assert meta == {}
    assert body == "just a body"


# ---------------------------------------------------------------------------
# list / resolve
# ---------------------------------------------------------------------------

def test_list_handoffs_missing_dir(handoff_dir):
    assert list_handoffs() == []


def test_list_handoffs_newest_first(handoff_dir):
    import time

    old = handoff_dir / "2026-01-01-0000-old.md"
    old.write_text(_compose({"exported_at": "2026-01-01T00:00:00"}, "old"), encoding="utf-8")
    time.sleep(0.02)
    new = handoff_dir / "2026-02-02-0000-new.md"
    new.write_text(_compose({"exported_at": "2026-02-02T00:00:00"}, "new"), encoding="utf-8")

    names = [info.name for info in list_handoffs()]
    assert names == ["2026-02-02-0000-new", "2026-01-01-0000-old"]


def test_resolve_exact_stem(handoff_dir):
    path = handoff_dir / "2026-01-01-0000-ess.md"
    path.write_text("x", encoding="utf-8")
    assert _resolve("2026-01-01-0000-ess") == path


def test_resolve_substring(handoff_dir):
    path = handoff_dir / "2026-01-01-0000-ess-api.md"
    path.write_text("x", encoding="utf-8")
    assert _resolve("ess-api") == path


def test_resolve_ambiguous_raises(handoff_dir):
    for stem in ("2026-01-01-0000-ess-a", "2026-01-02-0000-ess-b"):
        (handoff_dir / f"{stem}.md").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        _resolve("ess-")


def test_resolve_missing_raises(handoff_dir):
    with pytest.raises(FileNotFoundError):
        _resolve("nope")


def test_read_handoff(handoff_dir):
    path = handoff_dir / "2026-01-01-0000-ess.md"
    path.write_text(
        _compose({"source_dir": "D:\\a", "exported_at": "2026-01-01T00:00:00"},
                 "## 踩过的坑\n签名要 URL 编码"),
        encoding="utf-8",
    )

    loaded = read_handoff("ess")

    assert loaded.meta["source_dir"] == "D:\\a"
    assert "URL 编码" in loaded.body


# ---------------------------------------------------------------------------
# import message
# ---------------------------------------------------------------------------

def test_build_import_message_has_boundary(tmp_path):
    h = Handoff(path=tmp_path / "x.md",
                meta={"source_dir": "D:\\a", "exported_at": "2026-01-01"},
                body="## 这次在做什么\n接口对接")
    msg = build_import_message(h)

    assert '<handoff source="D:\\a"' in msg
    assert "</handoff>" in msg
    assert "接口对接" in msg
    # 必须带一句让模型确认理解的引导
    assert "确认你已理解" in msg


# ---------------------------------------------------------------------------
# summarize_for_handoff
# ---------------------------------------------------------------------------

_MSGS = [
    {"role": "user", "content": "帮我看看签署接口"},
    {"role": "assistant", "content": "好的"},
    {"role": "user", "content": "回调怎么校验"},
    {"role": "assistant", "content": "校验 timestamp"},
]


def test_summarize_returns_summary_block():
    client = _FakeClient(["<analysis>草稿</analysis><summary>## 这次在做什么\n签署接口</summary>"])
    out = summarize_for_handoff(client, "test-model", _MSGS)

    assert out == "## 这次在做什么\n签署接口"
    assert client.calls == 1
    # 摘要不需要推理
    assert client.last_kwargs["strip_thinking"] is True


def test_summarize_raises_on_empty_output():
    client = _FakeClient(["", ""])
    with pytest.raises(EmptySummaryError):
        summarize_for_handoff(client, "test-model", _MSGS)
    assert client.calls == 2


def test_summarize_retries_on_ptl():
    ptl = Exception("maximum context length exceeded")
    client = _FakeClient([ptl, "<summary>OK</summary>"])

    out = summarize_for_handoff(client, "test-model", _MSGS)

    assert out == "OK"
    assert client.calls == 2


# ---------------------------------------------------------------------------
# export_handoff
# ---------------------------------------------------------------------------

def test_export_writes_file_with_frontmatter(handoff_dir):
    client = _FakeClient(["<summary>## 已经完成\n登录接口通了</summary>"])

    path = export_handoff(
        client, "test-model", _MSGS,
        cwd="D:\\proj\\ess", name="ess-api", session_id="abc123", branch="feat/x",
    )

    assert path.exists()
    assert path.parent == handoff_dir
    assert path.name.endswith("-ess-api.md")

    meta, body = _parse(path.read_text(encoding="utf-8"))
    assert meta["source_dir"] == "D:\\proj\\ess"
    assert meta["branch"] == "feat/x"
    assert meta["session_id"] == "abc123"
    assert "登录接口通了" in body


def test_export_never_writes_on_empty_summary(handoff_dir):
    client = _FakeClient(["", ""])

    with pytest.raises(EmptySummaryError):
        export_handoff(client, "test-model", _MSGS, cwd="D:\\a")

    assert list(handoff_dir.glob("*.md")) == []


def test_export_rejects_empty_messages(handoff_dir):
    client = _FakeClient([])
    with pytest.raises(ValueError):
        export_handoff(client, "test-model", [])


# ---------------------------------------------------------------------------
# 模型生成的标题（替代 session_id 做文件名）
# ---------------------------------------------------------------------------

def test_draft_extracts_title():
    client = _FakeClient([
        "<title>同e签签署接口对接</title>"
        "<summary>## 这次在做什么\n接口对接</summary>"
    ])
    draft = draft_handoff(client, "test-model", _MSGS)

    assert draft.title == "同e签签署接口对接"
    assert "接口对接" in draft.body
    assert "<title>" not in draft.body


def test_draft_without_title_yields_empty_title():
    client = _FakeClient(["<summary>正文</summary>"])
    draft = draft_handoff(client, "test-model", _MSGS)

    assert draft.title == ""
    assert draft.body == "正文"


def test_draft_strips_title_when_model_ignores_summary_wrapper():
    # 模型完全不听格式 → _format_compact_summary 退化成原文，<title> 必须剥掉
    client = _FakeClient(["<title>标题</title>\n正文内容"])
    draft = draft_handoff(client, "test-model", _MSGS)

    assert draft.title == "标题"
    assert "<title>" not in draft.body
    assert "正文内容" in draft.body


def test_export_uses_model_title_for_filename(handoff_dir):
    client = _FakeClient(["<title>同e签签署接口</title><summary>正文</summary>"])

    path = export_handoff(client, "test-model", _MSGS, cwd="D:\\a")

    assert path.name.endswith("-同e签签署接口.md")
    meta, _ = _parse(path.read_text(encoding="utf-8"))
    assert meta["title"] == "同e签签署接口"


def test_export_explicit_name_wins_over_model_title(handoff_dir):
    client = _FakeClient(["<title>模型标题</title><summary>正文</summary>"])

    path = export_handoff(client, "test-model", _MSGS, cwd="D:\\a", name="my-name")

    assert path.name.endswith("-my-name.md")


def test_export_falls_back_to_short_session_id(handoff_dir):
    """没有标题也没有名字时，用 session_id 前 8 位，绝不整串 UUID。"""
    client = _FakeClient(["<summary>正文</summary>"])
    uuid_hex = "80f1997487aa40f69f2ea523ece0dc01"

    path = export_handoff(client, "test-model", _MSGS, cwd="D:\\a",
                          session_id=uuid_hex)

    assert "80f19974" in path.name
    assert uuid_hex not in path.name


# ---------------------------------------------------------------------------
# 命令层回归：/export 无参数时不能把 session_id 当 name 传下去
# ---------------------------------------------------------------------------

def test_cmd_export_uses_model_title_when_no_name(handoff_dir, monkeypatch):
    """回归：handler 曾用 `args or session_id` 填 name，导致模型标题永远被短路。"""
    from types import SimpleNamespace

    from rich.console import Console

    import commands
    from tui import rendering

    class _SilentSpinner:
        def __init__(self, *_a, **_k):
            pass

        def start(self, *_a, **_k):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(rendering, "SpinnerManager", _SilentSpinner)

    client = _FakeClient(["<title>同e签签署接口</title><summary>正文</summary>"])
    ctx = SimpleNamespace(
        console=Console(),
        compact_service=SimpleNamespace(client=client, model="test-model"),
        engine=SimpleNamespace(get_messages=lambda: _MSGS),
        session_store=SimpleNamespace(session_id="c3fc4d8661ea46b3809c47a13dcd4a89"),
        cwd="D:\\a",
        pending_query=None,
    )

    commands._cmd_export(ctx, "")

    files = list(handoff_dir.glob("*.md"))
    assert len(files) == 1, "应当产出一个交接说明"
    assert files[0].name.endswith("-同e签签署接口.md")
    assert "c3fc4d8661ea" not in files[0].name
