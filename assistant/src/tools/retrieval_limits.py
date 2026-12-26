"""Shared explicit recall limits; automatic RAG retains its own policy."""
MIN_RECALL_TOKENS = 500
MAX_RECALL_TOKENS = 24000
DEFAULT_RECALL_TOKENS = 4000


def valid_recall_budget(value):
    return type(value) is int and MIN_RECALL_TOKENS <= value <= MAX_RECALL_TOKENS


def recall_budget_error(name):
    return {"error": f"{name} must be an integer between {MIN_RECALL_TOKENS} and {MAX_RECALL_TOKENS}"}
