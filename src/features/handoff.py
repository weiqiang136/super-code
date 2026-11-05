"""Handoff documents — distill a conversation into a transferable brief.

A handoff is a plain markdown file under ``~/.config/super-code/handoffs/``.
It captures what another assistant (or a colleague) needs in order to pick up
the work in a *different* working directory, where neither the original files
nor the conversation history are reachable.

Design notes
------------
* This module is TUI-agnostic: it never prints and never reads stdin. Command
  handlers own all presentation and interaction.
* The prompt is deliberately NOT ``compact.COMPACT_PROMPT``. Compaction
  optimises for "continue this exact session"; a handoff optimises for
  "transfer the conclusions to an unrelated directory". The latter must drop
  file paths and keep transferable facts.
* An empty summary is never written to disk (see the 2026-08-16 incident where
  an empty summary overwrote a session history).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import subprocess

from core.llm import LLMClient
# 复用 compact 的瘦身与容错零件；两个下划线开头的 helper 属于同包内共享，
# 不对外暴露，改动它们时需要同步检查本模块。
from features.compact import (
    COMPACT_MAX_OUTPUT_TOKENS,
    EMPTY_SUMMARY_RETRY_MAX,
    PTL_RETRY_MAX,
    EmptySummaryError,
    _drop_head_for_ptl,
    _fix_alternation,
    _format_compact_summary,
    _is_ptl_error,
    _strip_media,
    prune_tool_results,
)

HANDOFF_DIR = Path.home() / ".config" / "super-code" / "handoffs"

HANDOFF_SYSTEM = (
    "You write handoff briefs. A different assistant, with no access to the "
    "original conversation or files, will read this brief to continue the work."
)

HANDOFF_PROMPT = """\
IMPORTANT: Do NOT call any tools or functions. Output ONLY plain text.

The user is leaving this working directory. Whoever reads your brief will NOT \
see this conversation and will NOT have access to the files mentioned in it. \
Write a brief that lets them continue the work from a different directory.

Hard rules:
- Write TRANSFERABLE knowledge, not file paths. Bad: "modified src/auth.py \
line 42". Good: "the callback must validate timestamp and sign; sign is \
base64-encoded then URL-encoded".
- Keep concrete details: endpoint paths, field names, constants, exact error \
messages, version numbers.
- Never write "see the file X" — the reader cannot open it.
- Skip anything that only made sense inside this session (tool output noise, \
exploration dead ends that taught nothing).

First draft your thinking inside an <analysis> block (it will be discarded), \
then emit a <title> block, then the brief in a <summary> block.

<title> becomes the filename the user sees in /export list, so it must be \
recognisable at a glance: what the work was about, in the user's own words \
(Chinese is fine). Max 12 words. No file paths, no dates, no UUIDs.

<summary>
## 这次在做什么
一句话说清目标。

## 已经完成
可以验收的成果。带具体接口、字段名、数值。

## 关键决策与理由
为什么这么选，放弃了什么方案。

## 踩过的坑
现象 → 根因 → 结论。让别人能直接绕开。

## 没做完的 / 下一步
具体的下一步动作。

## 涉及的关键资源
仅在理解结论必要时列出：接口文档、配置项、外部系统名。不写本机文件路径。
</summary>

REMINDER: Output ONLY plain text. No tool calls.\
"""


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class HandoffInfo:
    """Lightweight listing entry (does not hold the brief body)."""

    path: Path
    name: str
    exported_at: str
    source_dir: str
    size_bytes: int


@dataclass
class Handoff:
    """A loaded handoff: frontmatter + body."""

    path: Path
    meta: dict[str, str]
    body: str


@dataclass
class HandoffDraft:
    """Freshly distilled handoff before it is written to disk.

    ``title`` is model-generated and used as the filename slug, because a
    session UUID is meaningless to the user browsing ``/export list``.
    """

    title: str
    body: str


# ---------------------------------------------------------------------------
# Model output parsing
# ---------------------------------------------------------------------------

_TITLE_TAG_RE = re.compile(r"<title>.*?</title>", re.DOTALL | re.IGNORECASE)


def _extract_tag(text: str, tag: str) -> str:
    """Pull the text of a single ``<tag>...</tag>`` block. Missing → ""."""
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text or "",
                      re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


# ---------------------------------------------------------------------------
# Frontmatter
# ---------------------------------------------------------------------------

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


def _compose(meta: dict[str, str], body: str) -> str:
    lines = ["---"]
    for key, value in meta.items():
        lines.append(f"{key}: {value}")
    lines.append("---")
    lines.append("")
    lines.append(body.strip())
    lines.append("")
    return "\n".join(lines)


def _parse(text: str) -> tuple[dict[str, str], str]:
    """Split a handoff file into (frontmatter, body).

    值里可能含冒号（Windows 路径 ``D:\\proj``、ISO 时间），所以只在第一个
    冒号处切分，右侧原样保留。
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, text[match.end():]


# ---------------------------------------------------------------------------
# Naming / lookup
# ---------------------------------------------------------------------------

def _slugify(text: str) -> str:
    """Path-safe slug. Keeps CJK characters (中文项目名很常见)."""
    slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", text or "").strip("-")
    return slug[:40] or "handoff"


def _resolve(ref: str) -> Path:
    """Resolve a user-supplied reference to an existing handoff file.

    Accepts an explicit path, an exact stem, or an unambiguous substring.
    Raises ValueError on ambiguity and FileNotFoundError when nothing matches.
    """
    ref = (ref or "").strip()
    if not ref:
        raise ValueError("empty handoff reference")

    candidate = Path(ref)
    if candidate.is_file():
        return candidate

    direct = HANDOFF_DIR / f"{ref}.md"
    if direct.is_file():
        return direct

    if HANDOFF_DIR.is_dir():
        matches = [p for p in sorted(HANDOFF_DIR.glob("*.md")) if ref in p.stem]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous handoff reference {ref!r}: {len(matches)} matches"
            )

    raise FileNotFoundError(f"handoff not found: {ref}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_handoffs() -> list[HandoffInfo]:
    """List saved handoffs, newest first. Returns [] when the dir is absent."""
    if not HANDOFF_DIR.is_dir():
        return []

    infos: list[HandoffInfo] = []
    for path in HANDOFF_DIR.glob("*.md"):
        try:
            meta, _ = _parse(path.read_text(encoding="utf-8"))
            size = path.stat().st_size
        except OSError:
            continue
        infos.append(HandoffInfo(
            path=path,
            name=path.stem,
            exported_at=meta.get("exported_at", ""),
            source_dir=meta.get("source_dir", ""),
            size_bytes=size,
        ))

    infos.sort(key=lambda info: info.path.stat().st_mtime, reverse=True)
    return infos


def read_handoff(ref: str) -> Handoff:
    """Load a handoff by path, stem, or unambiguous substring."""
    path = _resolve(ref)
    meta, body = _parse(path.read_text(encoding="utf-8"))
    return Handoff(path=path, meta=meta, body=body)


def build_import_message(handoff: Handoff) -> str:
    """Wrap a handoff body in a boundary marker for injection into a session.

    The tag makes the provenance explicit so the model treats it as external
    background rather than as a user instruction.
    """
    source = handoff.meta.get("source_dir", "(unknown)")
    exported_at = handoff.meta.get("exported_at", "(unknown)")
    return (
        f'<handoff source="{source}" exported_at="{exported_at}">\n'
        f"{handoff.body.strip()}\n"
        "</handoff>\n\n"
        "以上是从另一个工作目录带来的交接说明，描述了当时的工作背景、关键决策和踩过的坑。"
        "请简要确认你已理解关键信息（尤其是踩过的坑和未完成事项），然后等待我的下一步指令。"
    )


def export_handoff(
    client: LLMClient,
    model: str,
    messages: list[dict],
    *,
    cwd: str = "",
    name: str = "",
    session_id: str = "",
    branch: str = "",
) -> Path:
    """Distill ``messages`` into a handoff file and return its path.

    The filename slug comes from ``name`` when the user supplied one, otherwise
    from the model-generated title, otherwise from a short session-id prefix —
    a raw UUID is the last resort, never the default.

    Raises EmptySummaryError when the model returns no usable text — callers
    must NOT write an empty brief over an existing file.
    """
    if not messages:
        raise ValueError("no messages to export")

    draft = draft_handoff(client, model, messages)

    slug_source = name or draft.title or session_id[:8] or "handoff"

    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    # 文件名用本地时间（人读），frontmatter 用 UTC（format_local_time 会把
    # 无 tz 的值当 UTC 处理，写本地时间会整体偏移一个时区）。
    now = datetime.now()
    path = HANDOFF_DIR / f"{now.strftime('%Y-%m-%d-%H%M')}-{_slugify(slug_source)}.md"

    meta: dict[str, str] = {
        "source_dir": cwd or "(unknown)",
        "branch": branch or "(unknown)",
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "title": draft.title or slug_source,
    }
    if session_id:
        meta["session_id"] = session_id

    path.write_text(_compose(meta, draft.body), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Summarisation (internal)
# ---------------------------------------------------------------------------

def summarize_for_handoff(client: LLMClient, model: str,
                          messages: list[dict]) -> str:
    """Return only the brief body. Thin wrapper kept for callers/tests."""
    return draft_handoff(client, model, messages).body


def draft_handoff(client: LLMClient, model: str,
                  messages: list[dict]) -> HandoffDraft:
    """Run the handoff prompt and return (title, body).

    Mirrors ``CompactService.compact``'s PTL and empty-output handling:
    truncate from the head on prompt-too-long, retry once on empty output,
    then raise EmptySummaryError.
    """
    prepared = _prepare(messages)
    if prepared and prepared[-1].get("role") == "user":
        # 与 compact.py 同理：末尾若残留 user（含 tool_result），会和追加的
        # prompt 合并成一条混合 content，下游多模态分支会丢 tool_result → 400。
        prepared.append({"role": "assistant", "content": "Acknowledged."})
    prepared.append({"role": "user", "content": HANDOFF_PROMPT})
    if prepared[0].get("role") != "user":
        prepared.insert(0, {"role": "user", "content": "(conversation start)"})
    prepared = _fix_alternation(prepared)

    attempt = 0
    empty_retries = 0
    while True:
        try:
            response = client.create(
                model=model,
                max_tokens=COMPACT_MAX_OUTPUT_TOKENS,
                system=HANDOFF_SYSTEM,
                messages=prepared,
                strip_thinking=True,
            )
        except Exception as exc:
            if not _is_ptl_error(exc) or attempt >= PTL_RETRY_MAX:
                raise
            truncated = _drop_head_for_ptl(prepared)
            if truncated is None:
                raise
            prepared = truncated
            attempt += 1
            continue

        raw = _extract_text(response)
        title = _extract_tag(raw, "title")
        body = _format_compact_summary(raw)
        # 模型没按格式写 <summary> 时，_format_compact_summary 会退化成原文，
        # 此时 <title> 块会残留在正文里，兜底剥掉。
        body = _TITLE_TAG_RE.sub("", body).strip()
        if body:
            return HandoffDraft(title=title, body=body)
        if empty_retries >= EMPTY_SUMMARY_RETRY_MAX:
            raise EmptySummaryError(
                "交接说明生成失败：模型返回空文本（思考模型常见）。未写入任何文件。"
            )
        empty_retries += 1


def _prepare(messages: list[dict]) -> list[dict]:
    """Strip media and prune oversized tool results before summarising."""
    pruned, _stats = prune_tool_results(_strip_media(messages))
    return pruned


def _extract_text(response: Any) -> str:
    """Concatenate text blocks from a non-streaming LLM response."""
    parts: list[str] = []
    for block in getattr(response, "content", None) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif hasattr(block, "text"):
            parts.append(block.text)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def detect_branch(cwd: str) -> str:
    """Best-effort current git branch name. Returns "" outside a repo.

    Windows 下必须显式指定 encoding：默认 GBK 会在含非 ASCII 的路径上
    解码崩溃（参考 V3.3.18 的同类修复）。
    """
    if not cwd:
        return ""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
    except Exception:
        return ""
    if result.returncode != 0:
        return ""
    return (result.stdout or "").strip()
