"""KVMem Pure-Python Plugin Registry and 4-Hook Context Pipeline.

Zero third-party dependencies. Plugins are opt-in (default OFF) and wrap the
OpenAI-compatible API surface cleanly without modifying any inference backend.
"""
from __future__ import annotations

from typing import Any

from .live_compact import LiveCompactL1Plugin
from .usage import normalize_kvmem_usage


PLUGIN_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "live-compact",
        "config_key": "PluginLiveCompact",
        "layer": "L1",
        "default_enabled": False,
        "name_zh": "Live Compact · L1 工具结果瘦身",
        "name_en": "Live Compact · L1 tool output compaction",
        "summary_zh": "缩短长日志和源码输出，供编程 Agent 按需回查。摘要可能漏掉关键细节。",
        "summary_en": "Compacts large tool outputs for coding agents. Summaries may omit details. Disable for tasks requiring full text.",
        "detail_zh": "仅处理聊天补全接口的工具输出。原文临时保存在本地内存中，可能被淘汰。模型每次请求最多内部回查 3 轮，可能漏查、误改代码或在达到上限后仍输出工具调用，未给出答案。节省 Token 不保证提速或保持准确率。通读文档、逐字引用、跨段核对时建议关闭，并在新会话重新提供原文。也可用请求头 X-KVMem-L1: off 跳过本次网关插件处理（含证据保护）。",
        "detail_en": "For Chat Completions tool output. Originals are kept temporarily in local memory and may be evicted. Up to three internal recall rounds per request may miss evidence, introduce coding errors or end with a tool call instead of an answer. Fewer tokens do not guarantee faster or equally accurate results. For full documents, exact quotes or cross-section checks, disable and resend the original in a fresh session. Use X-KVMem-L1: off to bypass all gateway plugins for one request, including evidence protection.",
        "options": [
            {
                "config_key": "PluginLiveCompactBudgetGuard",
                "type": "boolean",
                "default": True,
                "label_zh": "KVMem 预算护栏",
                "label_en": "KVMem budget guard",
                "help_zh": "自动读取 KVMem 历史预算：在预算充裕时仅外置超大工具输出，接近预算上限时提高瘦身灵敏度。",
                "help_en": "Reads KVMem history budget from /props: keeps moderate tool outputs inline while comfortably within budget.",
            },
            {
                "config_key": "PluginLiveCompactFailureEvidence",
                "type": "boolean",
                "default": False,
                "label_zh": "测试失败后补回证据（实验性）",
                "label_en": "Restore evidence on test failure (experimental)",
                "help_zh": "已有压缩记录时，从当前会话中提取 pytest 失败信息、测试断言和相关 Python 源码。最多补回两次。片段可能过时或无关，编辑前请核对当前文件。短日志可能更慢，修好目标用例后也可能引入回归。",
                "help_en": "After compaction, surface pytest failures, assertions and related Python excerpts from this session, at most twice. Snippets can be stale or unrelated. Verify before editing. Short logs can be slower. Run independent regression tests."
            },
            {
                "config_key": "PluginLiveCompactDelayedEvidence",
                "type": "boolean",
                "default": False,
                "label_zh": "补回时等待重复查找失败（B）",
                "label_en": "Wait for repeated lookup failures (B)",
                "help_zh": "仅在开启自动补回后生效。查找多轮落空时再提示，优先保留断言和未定义名称。对部分任务可能延缓修复。",
                "help_en": "Only with evidence recovery. Wait for misses across multiple turns and prioritize assertion mismatches and unresolved names. May delay a fix."
            },
            {
                "config_key": "PluginLiveCompactFocusedEvidence",
                "type": "boolean",
                "default": False,
                "label_zh": "按需补回（B 精简版，实验性）",
                "label_en": "Selective evidence (experimental)",
                "help_zh": "需开启自动补回和 B。只统计整轮落空，同一表达式跨三轮搜索落空或空替换被拒时可补充提示。遇到同名类的身份断言时沿用 B。只使用当前会话资料，可能错过有效线索、重复搜索或令代码回归。短日志未必提速，提交前应独立复测。",
                "help_en": "Requires recovery and B. Checks fully missed turns, repeated searches and rejected empty edits. Class identity assertions keep B behavior. Session excerpts can mislead or delay repairs. Check regressions independently."
            },
        ],
    },
)


def plugin_catalog() -> list[dict[str, Any]]:
    return [dict(item) for item in PLUGIN_CATALOG]


def enabled_plugin_ids(parameters: dict[str, Any] | None) -> list[str]:
    if not isinstance(parameters, dict):
        return []
    enabled: list[str] = []
    for entry in PLUGIN_CATALOG:
        if bool(parameters.get(entry["config_key"], entry["default_enabled"])):
            enabled.append(entry["id"])
    return enabled


def build_plugin_runner(parameters: dict[str, Any] | None) -> "PluginRunner | None":
    """Construct a PluginRunner from launcher parameters, or None if all plugins are off."""
    if not isinstance(parameters, dict):
        return None
    plugins = []
    if bool(parameters.get("PluginLiveCompact", False)):
        budget = parameters.get("Budget")
        reserve = parameters.get("Reserve")
        plugins.append(
            LiveCompactL1Plugin(
                kvmem_budget=int(budget) if isinstance(budget, int) and budget > 0 else 0,
                kvmem_reserve=int(reserve) if isinstance(reserve, int) and reserve > 0 else 0,
                kvmem_budget_guard=bool(parameters.get("PluginLiveCompactBudgetGuard", True)),
                adaptive_l1=True,
                enhanced_ingress=True,
                failure_evidence=bool(parameters.get("PluginLiveCompactFailureEvidence", False)),
                delayed_evidence=bool(parameters.get("PluginLiveCompactDelayedEvidence", False)),
                focused_evidence=bool(parameters.get("PluginLiveCompactFocusedEvidence", False)),
            )
        )
    if not plugins:
        return None
    return PluginRunner(plugins)


class PluginRunner:
    """Lightweight 4-Hook plugin pipeline (on_props, before_request, on_tool_call, after_response)."""

    def __init__(self, plugins: list[Any] | None = None) -> None:
        self.plugins: list[Any] = [p for p in (plugins or []) if p is not None]

    def use(self, plugin: Any) -> "PluginRunner":
        if plugin is not None:
            self.plugins.append(plugin)
        return self

    @property
    def active_ids(self) -> list[str]:
        return [getattr(p, "name", "plugin") for p in self.plugins]

    def on_props(self, props: dict[str, Any]) -> None:
        for plugin in self.plugins:
            fn = getattr(plugin, "on_props", None)
            if callable(fn):
                fn(props)

    def before_request(self, ctx: dict[str, Any]) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {}
        all_deferred = bool(self.plugins)
        for plugin in self.plugins:
            fn = getattr(plugin, "before_request", None)
            if not callable(fn):
                continue
            res = fn(ctx) or {}
            name = getattr(plugin, "name", "plugin")
            if res.get("diagnostics"):
                diagnostics[name] = res["diagnostics"]
            if res.get("stand_down"):
                return {
                    "stand_down": True,
                    "deferred_passthrough": False,
                    "plugin": name,
                    "diagnostics": diagnostics,
                }
            if not res.get("deferred_passthrough"):
                all_deferred = False
        return {
            "stand_down": False,
            "deferred_passthrough": all_deferred,
            "diagnostics": diagnostics,
        }

    def on_tool_call(self, ctx: dict[str, Any], tool_call: dict[str, Any]) -> dict[str, Any]:
        for plugin in self.plugins:
            fn = getattr(plugin, "on_tool_call", None)
            if not callable(fn):
                continue
            res = fn(ctx, tool_call) or {}
            if res.get("handled"):
                return {**res, "plugin": getattr(plugin, "name", "plugin")}
        return {"handled": False}

    def after_response(
        self,
        ctx: dict[str, Any],
        assistant_msg: dict[str, Any],
        raw_usage: dict[str, Any] | None,
    ) -> dict[str, int] | None:
        normalized = normalize_kvmem_usage(raw_usage)
        for plugin in self.plugins:
            fn = getattr(plugin, "after_response", None)
            if callable(fn):
                fn(ctx, assistant_msg, normalized, raw_usage)
        return normalized

    def on_abort(self, session_id: str) -> None:
        """Drop a failed request's private turns before a retry."""
        for plugin in self.plugins:
            hook = getattr(plugin, "on_abort", None)
            if callable(hook):
                hook(session_id)

    def close(self) -> None:
        for plugin in self.plugins:
            hook = getattr(plugin, "on_stop", None)
            if callable(hook):
                hook()

    def get_status(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for plugin in self.plugins:
            name = getattr(plugin, "name", "plugin")
            fn = getattr(plugin, "get_status", None)
            out[name] = fn() if callable(fn) else {"active": True}
        return out
