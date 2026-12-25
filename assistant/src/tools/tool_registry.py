from copy import deepcopy
from typing import Callable, Any
from .desktop_tools import DESKTOP_TOOL_SCHEMAS
from common.user_approvals import ASK_DESKTOP_SCHEMA, ASK_WEB_SCHEMA, ASK_MEMORY_SCHEMA
from sandbox.package_requests import REQUEST_PACKAGE_SCHEMA
from sandbox.tools import SANDBOX_EXEC_SCHEMA, SANDBOX_INSTALL_SCHEMA
from tools.repo_tool import REPO_SCHEMA

SUMMARY_PROMPT = {
    "summary": {"type": "string", "description": "UI label, e.g. Checking parser tests."}
}


TOOLS = [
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
                "Search the public web for current or verifiable facts. Check source quality and dates."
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
                "results are incomplete, narrow the request or raise the budget."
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
                            "Return budget. Use less for one fact, more for code or multiple turns."
                        ),
                        "minimum": 500,
                        "maximum": 30000,
                        "default": 10000
                    }
                },
                "required": ["request"],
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
                        "minimum": 500,
                        "maximum": 30000,
                        "default": 10000,
                    }
                },
                "required": ["request"],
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
                            "Zero-based index from matched_turns or skipped_turns."
                        )
                    },
                    "max_tokens": {
                        "type": "integer",
                        "description": (
                            "Truncate the turn to this token budget."
                        ),
                        "minimum": 500,
                        "maximum": 30000,
                        "default": 8000
                    }
                },
                "required": ["turn_index"]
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

