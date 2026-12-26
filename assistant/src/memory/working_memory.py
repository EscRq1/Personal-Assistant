"""Deterministic raw working window. Archiving never rewrites canonical turns."""
from tools.estimate_tokens import estimate_tokens

MAX_LIVE_TURNS = 12
MAX_LIVE_TOKENS = 10000


def render_turn(entry):
    lines = [f"Turn {entry['index']}"]
    for message in entry.get("turn", []):
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            lines.append(f"{str(message.get('role', 'unknown')).title()}: {message['content']}")
    return "\n".join(lines)


def split_working_turns(turns, *, max_turns=MAX_LIVE_TURNS, budget=MAX_LIVE_TOKENS):
    """Archive the older prefix, retain a contiguous recent suffix.

    Always retain the newest canonical turn, even if it alone exceeds the
    prompt budget. The renderer clips its *display* rather than losing data.
    """
    used = 0
    count = 0
    for entry in reversed(turns[-max_turns:]):
        cost = estimate_tokens(render_turn(entry)) + 2
        if count and used + cost > budget:
            break
        count += 1
        used += cost
    boundary = len(turns) - count
    return turns[:boundary], turns[boundary:]


def render_working_window(turns, archived_count, *, budget=MAX_LIVE_TOKENS):
    if not turns:
        return ""
    header = ("Recent raw turns (older or clipped turns remain available through "
              "search_current_chat and get_chat_turn; request an explicit token budget). "
              f"Archived turns: {archived_count}.\n")
    body = "\n\n".join(render_turn(entry) for entry in turns)
    if estimate_tokens(header + body) <= budget:
        return header + body
    # Preserve both ends of the most recent context, including the latest
    # reply. Binary search using the same estimate used for admission.
    marker = "\n[...raw context omitted; retrieve original turns by index...]\n"
    lo, hi = 0, len(body)
    result = header + marker
    while lo <= hi:
        mid = (lo + hi) // 2
        first, last = (mid + 1) // 2, mid // 2
        candidate = header + body[:first] + marker + (body[-last:] if last else "")
        if estimate_tokens(candidate) <= budget:
            result = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return result if estimate_tokens(result) <= budget else ""
