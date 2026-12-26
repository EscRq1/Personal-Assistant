"""One bounded retrieval policy for prompt-time and explicit memory recall."""
import json
import re
from dataclasses import dataclass

from tools.estimate_tokens import estimate_tokens

HISTORICAL = re.compile(r"\b(previous|earlier|past|histor(?:y|ical)|last (?:week|month|year)|used to|changed|before|remember|recall)\b", re.I)
PROCEDURAL = re.compile(r"\b(how (?:to|did|do we|can we)|fix|solve|solution|workflow|patch|debug|implement|configure|setup|procedure)\b", re.I)
PERSONAL = re.compile(r"\b(my|mine|our|we|i|me|его|мой|моя|мои|наш|мы)\b", re.I)


@dataclass(frozen=True)
class RetrievalRoute:
    mode: str
    graph: bool = False
    episodic: bool = False
    procedural: bool = False
    historical: bool = False


def query_excerpt(query, cap=6000):
    query = query.strip()
    return query if len(query) <= cap else query[:cap//2] + "\n" + query[-cap//2:]


def route_query(query, basic, *, explicit=False, entity_match=False):
    historical = bool(HISTORICAL.search(query))
    procedural = bool(PROCEDURAL.search(query))
    if explicit or basic.get("force_rag"):
        return RetrievalRoute("deep_recall", True, True, procedural, historical)
    if basic.get("reason") in {"empty_query", "trivial_conversation"}:
        return RetrievalRoute("direct")
    if basic.get("route") == "current_context" and not entity_match and not historical:
        return RetrievalRoute("working")
    if not historical and not procedural and ((entity_match and basic.get("use_rag")) or PERSONAL.search(query)):
        return RetrievalRoute("structured", True)
    if basic.get("use_rag") or (entity_match and (historical or procedural)):
        return RetrievalRoute("layered", True, True, procedural, historical)
    if PERSONAL.search(query) and not procedural:
        return RetrievalRoute("personal", True)
    return RetrievalRoute("direct")


def cancelled(ctx):
    return ctx is not None and ctx.cancel_event.is_set()


def pack(rows, token_budget):
    """Keep source labels intact; never emit half a JSON record."""
    out, used = [], 0
    for row in rows:
        record = dict(row)
        # A single long historical turn should not exclude all other evidence.
        if "text" in record:
            record["text"] = str(record["text"])[:6000]
        if "sources" in record:
            record["sources"] = record["sources"][:2]
        cost = estimate_tokens(json.dumps(record, ensure_ascii=False))
        if used + cost > token_budget:
            if "text" in record and token_budget - used >= 200:
                original = record["text"]
                record["text"] = original[:max(0, int(len(original)*(token_budget-used)/max(1,cost)*0.7))]
                record["truncated"] = True
                cost = estimate_tokens(json.dumps(record, ensure_ascii=False))
            if used + cost > token_budget or not record.get("text", "x"):
                continue
        out.append(record)
        used += cost
    return out, used


class MemoryRetrievalController:
    def __init__(self, manager, background):
        self.manager = manager
        self.background = background

    def _episodic(self, query, *, top_n, exclude_chat_id, ctx):
        candidates = self.manager.get_memory_candidates_detailed(
            query, conversation_limit=5, turns_per_conversation=6,
            exclude_chat_id=exclude_chat_id)[:24]
        if not candidates or cancelled(ctx):
            return [], "empty"
        docs = []
        for i, candidate in enumerate(candidates):
            value = candidate["text"]
            if len(value) > 4000:
                value = value[:2000] + "\n[...omitted...]\n" + value[-2000:]
            docs.append(f"[CANDIDATE {i}]\n{value}")
        try:
            results = self.background.rerank(query, docs, min(top_n, len(docs)),
                cancel=ctx.cancel_event if ctx is not None else None)
            if cancelled(ctx):
                return [], "cancelled"
            selected, seen = [], set()
            for result in results or []:
                score = float(result.get("relevance_score", 0))
                if score < 0.20:
                    continue
                match = re.match(r"^\[CANDIDATE (\d+)\]", str(result.get("document", "")))
                index = int(match.group(1)) if match else result.get("index")
                if type(index) is int and 0 <= index < len(candidates) and index not in seen:
                    seen.add(index)
                    selected.append(dict(candidates[index], relevance_score=score))
            # A successful negative rerank is not a model failure.
            return selected[:top_n], "cpu_reranked"
        except Exception as exc:
            print(f"[MEMORY] CPU reranker unavailable; using bounded RRF fallback: {exc}")
            return candidates[:min(3, top_n)], "rrf_fallback"

    def retrieve(self, query, *, explicit=False, top_n=8, exclude_chat_id=None, ctx=None):
        query = query_excerpt(query)
        if cancelled(ctx) or not query:
            return RetrievalRoute("direct"), [], [], "none"
        basic = self.manager.rag_gate.evaluate_basic(query)
        try:
            matches = self.manager.graph.lookup(query) if basic.get("reason") != "trivial_conversation" else []
        except Exception as exc:
            print(f"[MEMORY] Graph lookup unavailable: {exc}")
            matches = []
        entity_match = any(row["score"] >= 10 for row in matches)
        route = route_query(query, basic, explicit=explicit, entity_match=entity_match)
        print(f"[MEMORY ROUTER] mode={route.mode} graph={route.graph} episodic={route.episodic}")
        try:
            facts = self.manager.graph.search(query, exclude_chat_id=exclude_chat_id,
                                              history=route.historical) if route.graph else []
        except Exception as exc:
            print(f"[MEMORY] Graph recall unavailable: {exc}")
            facts = []
        # Structured lookup can miss aliases/implicit relationships; use
        # historical recall when the gate asked for memory and graph found none.
        needs_history = route.episodic or (route.graph and not facts and basic.get("use_rag"))
        episodes, mode = self._episodic(query, top_n=top_n, exclude_chat_id=exclude_chat_id, ctx=ctx) if needs_history and not cancelled(ctx) else ([], "structured")
        if cancelled(ctx):
            return route, [], [], "cancelled"
        return route, facts, episodes, mode

    def automatic(self, query, *, top_n=8, max_chars=12000, exclude_chat_id=None, ctx=None):
        route, facts, episodes, mode = self.retrieve(query, top_n=top_n,
                                                      exclude_chat_id=exclude_chat_id, ctx=ctx)
        knowledge, _ = pack([r for r in facts if r["kind"] != "procedure"], 1800)
        procedural, _ = pack([r for r in facts if r["kind"] == "procedure"], 900)
        history, _ = pack(episodes, max(1, min(3000, max_chars//4)))
        return {"history": [json.dumps(r, ensure_ascii=False) for r in history],
                "knowledge": json.dumps(knowledge, ensure_ascii=False) if knowledge else "",
                "procedural": json.dumps(procedural, ensure_ascii=False) if procedural else "",
                "profile_summary": self.manager.get_profile_summary(include_alternatives=False),
                "route": route.mode, "selection_mode": mode}

    def explicit(self, query, *, max_memory_tokens=10000, ctx=None, exclude_chat_id=None):
        if type(max_memory_tokens) is not int:
            return {"error": "max_memory_tokens must be an integer"}
        budget = max(0, min(10000, max_memory_tokens))
        route, facts, episodes, mode = self.retrieve(query, explicit=True, ctx=ctx,
                                                     exclude_chat_id=exclude_chat_id)
        if cancelled(ctx):
            return {"error": "Request cancelled."}
        knowledge, used = pack(facts, budget//2 if episodes else budget)
        memories, n = pack(episodes, budget-used)
        return {"query": query_excerpt(query), "found": bool(knowledge or memories),
                "selection_mode": mode, "route": route.mode, "knowledge": knowledge,
                "memories": memories, "estimated_tokens": used+n,
                "truncated": len(knowledge)<len(facts) or len(memories)<len(episodes)}
