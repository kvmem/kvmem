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
        "summary_zh": "仅启用 Layer 1 大工具回包外置与影子页按需回查，100% 保持 KVMem 前缀缓存（不启用 L2/L3）。",
        "summary_en": "Layer-1-only large tool-output offloading and shadow-page recall. Preserves KVMem prefix cache (L2/L3 disabled).",
        "detail_zh": (
            "适合 Claude Code / Codex / OpenCode / Cursor 等 Coding Agent 工作流。"
            "内置自适应触发（短对话零额外开销）与自动避让（客户端已启用 Live Compact 时自动透传）。"
        ),
        "detail_en": (
            "Recommended for coding-agent workflows (Claude Code, Codex, OpenCode, Cursor). "
            "Adaptive trigger adds zero overhead on short chats and auto-stands down if the client already runs Live Compact."
        ),
        "options": [
            {
                "config_key": "PluginLiveCompactBudgetGuard",
                "type": "boolean",
                "default": True,
                "label_zh": "KVMem 预算护栏",
                "label_en": "KVMem budget guard",
                "help_zh": "自动读取 KVMem 历史预算：在预算充裕时仅外置超大工具输出，接近预算上限时提高瘦身灵敏度。",
                "help_en": "Reads KVMem history budget from /props: keeps moderate tool outputs inline while comfortably within budget.",
            }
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

    def get_status(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for plugin in self.plugins:
            name = getattr(plugin, "name", "plugin")
            fn = getattr(plugin, "get_status", None)
            out[name] = fn() if callable(fn) else {"active": True}
        return out
