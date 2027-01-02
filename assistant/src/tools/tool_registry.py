from copy import deepcopy
from typing import Callable, Any
from .desktop_tools import DESKTOP_TOOL_SCHEMAS
from common.user_approvals import ASK_DESKTOP_SCHEMA, ASK_WEB_SCHEMA, ASK_MEMORY_SCHEMA
from sandbox.package_requests import REQUEST_PACKAGE_SCHEMA
from sandbox.tools import SANDBOX_EXEC_SCHEMA, SANDBOX_INSTALL_SCHEMA
from tools.repo_tool import REPO_SCHEMA
from adaptive_routing.task_cache import CACHE_SCHEMA
from adaptive_routing.execution_journal import INSPECT_LOG_SCHEMA
from tools.retrieval_limits import MIN_RECALL_TOKENS, MAX_RECALL_TOKENS, DEFAULT_RECALL_TOKENS

SUMMARY_PROMPT = {
    "summary": {"type": "string", "description": "UI label, e.g. Checking parser tests."}
}


RESOURCE_STATUS_SCHEMA = {"type": "function", "function": {
    "name": "resource_status",
    "description": "Read measured hardware/model/tool/swarm performance and estimated overhead. Recommendations are advisory only, never restrictions. Call when deciding whether to delegate or investigating performance; do not repeatedly poll.",
    "parameters": {"type": "object", "properties": {
        "scope": {"type": "string", "enum": ["all", "hardware", "inference", "swarm", "background", "tools"], "default": "all"}
    }, "additionalProperties": False}}}

TOOLS = [
    RESOURCE_STATUS_SCHEMA,
    CACHE_SCHEMA,
    INSPECT_LOG_SCHEMA,
    REPO_SCHEMA,
    SANDBOX_EXEC_SCHEMA,
    SANDBOX_INSTALL_SCHEMA,
    ASK_DESKTOP_SCHEMA,
    ASK_WEB_SCHEMA,
    ASK_MEMORY_SCHEMA,
    REQUEST_PACKAGE_SCHEMA,
    *DESKTOP_TOOL_SCHEMAS,
    {
        "type": "function",
        "function": {
            "name": "web_call",
            "description": (
                "Search the public web for current or verifiable facts. Check source quality and dates. Batch independent web/memory queries only after access is granted; do not batch dependent or task-control calls. "
                "Prefer direct web_call if you need results now: CPU explorer research costs more inference time. "
                "An explorer can make several retrieval calls, compare sources and extract a compact cited answer to a research question. "
                "Delegate an explorer only when you have independent useful work to do now and need the findings later in this task."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "request": {
                        "type": "string",
                        "description": (
                            "Specific topic and relevant dates or versions in plain language."
                        )
                    }
                },
                "required": ["request"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "memory_call",
            "description": (
                "Retrieve missing or ambiguous details from prior conversations. Use visible context and "
                "supplied memories first. For earlier turns in this chat use search_current_chat. If "
                "results are incomplete, narrow the request or raise the budget. Prefer direct memory_call if you need results now; "
                "explorer research costs more inference time. An explorer can make several retrieval calls, compare evidence "
                "and synthesize a compact cited answer to a research question. Delegate an explorer only when you can do independent useful work now "
                "and need the findings later in this task."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "request": {
                        "type": "string",
                        "description": (
                            "Specific past fact, decision or event needed."
                        )
                    },
                    "max_memory_tokens": {
                        "type": "integer",
                        "description": (
                            "Estimated evidence cap. Choose 500–2000 for a focused fact, 4000–8000 for several turns, up to 24000 for large evidence. No Observer summarization."
                        ),
                        "minimum": MIN_RECALL_TOKENS,
                        "maximum": MAX_RECALL_TOKENS,
                        "default": DEFAULT_RECALL_TOKENS
                    }
                },
                "required": ["request", "max_memory_tokens"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_notebook",
            "description": (
                "Replace the entire persistent notebook. Retain useful existing notes and add durable "
                "decisions, constraints or preferences missing from profile and history. Remove stale "
                "details. Exclude guesses, temporary reasoning and one-off tasks."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "notes": {
                        "type": "string",
                        "description": (
                            "Full replacement. Limit 2,048 estimated tokens (8,192 characters). Omitted notes are lost."
                        )
                    }
                },
                "required": ["notes"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_current_chat",
            "description": (
                "Find earlier turns in this chat by topic. Results preserve chronological indices. "
                "If truncated, narrow the query, increase tokens or use get_chat_turn."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "request": {
                        "type": "string",
                        "description": (
                            "Topic or detail to locate."
                        )
                    },
                    "tokens": {
                        "type": "integer",
                        "description": (
                            "Total return budget in tokens."
                        ),
                        "minimum": MIN_RECALL_TOKENS,
                        "maximum": MAX_RECALL_TOKENS,
                        "default": DEFAULT_RECALL_TOKENS,
                    }
                },
                "required": ["request", "tokens"],
            }
        }
    },
    {
    "type": "function",
    "function": {
        "name": "get_chat_turn",
        "description": (
            "Read one turn from this chat, including matches omitted by search_current_chat."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "turn_index": {
                        "type": "integer",
                        "description": (
                            "Semantic turn index from matched_turns or skipped_turns, not list position."
                        )
                    },
                    "max_tokens": {
                        "type": "integer",
                        "description": (
                            "Truncate the turn to this token budget."
                        ),
                        "minimum": MIN_RECALL_TOKENS,
                        "maximum": MAX_RECALL_TOKENS,
                        "default": DEFAULT_RECALL_TOKENS
                    }
                },
                "required": ["turn_index", "max_tokens"]
            }
        }
    },
]

TOOLS = deepcopy(TOOLS)

for tool in TOOLS:
    parameters = tool["function"]["parameters"]

    parameters.setdefault("properties", {}).update(SUMMARY_PROMPT)

    required = parameters.setdefault("required", [])
    if "summary" not in required:
        required.append("summary")

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {}


def register_tool(name: str, function: Callable[..., Any]) -> None:
    TOOL_FUNCTIONS[name] = function


def get_tool(name: str) -> Callable[..., Any] | None:
    return TOOL_FUNCTIONS.get(name)


def get_registered_tools() -> list[dict]:
    return [
        tool
        for tool in TOOLS
        if tool["function"]["name"] in TOOL_FUNCTIONS
    ]

