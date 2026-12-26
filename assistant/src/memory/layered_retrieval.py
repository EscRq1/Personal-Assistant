"""One bounded retrieval policy for prompt-time and explicit memory recall."""
import json
import math
import re
import time
from dataclasses import dataclass

from tools.estimate_tokens import estimate_tokens
from resources.ettin_reranker import relevance_threshold

HISTORICAL = re.compile(r"\b(previous(?:ly)?|earlier|past|histor(?:y|ical)|last (?:time|week|month|year)|used to|changed|before|remember|recall|we discussed|we talked about|what did we|how did we|what have we)\b", re.I)
PROCEDURAL = re.compile(r"\b(how (?:to|did|do we|can we)|fix|solve|solution|workflow|patch|debug|implement|configure|setup|procedure)\b", re.I)
PERSONAL = re.compile(r"\b(my|mine|our|мой|моя|мои|наш)\b", re.I)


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
    if basic.get("use_rag") and (historical or procedural or basic.get("reason") == "memory_intent"):
        return RetrievalRoute("layered", True, True, procedural, historical)
    if entity_match or basic.get("reason") == "personal_profile_topic":
        return RetrievalRoute("structured", True)
    if basic.get("use_rag"):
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
        started = time.perf_counter()
        candidates = self.manager.get_memory_candidates_detailed(
            query, conversation_limit=5, turns_per_conversation=6,
            exclude_chat_id=exclude_chat_id)[:24]
        rrf_scores = ",".join(f"{float(c.get('rrf', 0)):.5f}" for c in candidates) or "-"
        print(f"[RAG RRF] candidates={len(candidates)} "
              f"scores={rrf_scores} elapsed={time.perf_counter()-started:.3f}s", flush=True)
        if not candidates or cancelled(ctx):
            return [], "cancelled" if cancelled(ctx) else "empty"
        docs = []
        for candidate in candidates:
            value = candidate["text"]
            if len(value) > 4000:
                value = value[:2000] + "\n[...omitted...]\n" + value[-2000:]
            docs.append(value)
        try:
            threshold = relevance_threshold()
            rerank_start = time.perf_counter()
            results = self.background.rerank(query, docs, min(top_n, len(docs)),
                cancel=ctx.cancel_event if ctx is not None else None)
            if cancelled(ctx):
                return [], "cancelled"
            selected, seen, scores = [], set(), []
            for result in results or []:
                score = float(result["relevance_score"])
                if not math.isfinite(score):
                    raise ValueError("Non-finite reranking score")
                scores.append(score)
                if score < threshold:
                    continue
                index = result.get("index")
                if type(index) is int and 0 <= index < len(candidates) and index not in seen:
                    seen.add(index)
                    selected.append(dict(candidates[index], relevance_score=score))
            # A successful negative rerank is not a model failure.
            print(f"[RAG RERANK] model=ettin-32m-int8 device=cpu score_type=raw returned={len(scores)} scores={','.join(f'{x:.3f}' for x in scores) or '-'} "
                  f"threshold={threshold:.2f} below_threshold={sum(x < threshold for x in scores)} selected={len(selected[:top_n])} "
                  f"elapsed={time.perf_counter()-rerank_start:.3f}s", flush=True)
            return selected[:top_n], "cpu_reranked"
        except Exception as exc:
            if cancelled(ctx):
                return [], "cancelled"
            print(f"[MEMORY] CPU reranker unavailable; using bounded RRF fallback: {exc}")
            return candidates[:min(3, top_n)], "rrf_fallback"

    def retrieve(self, query, *, explicit=False, top_n=8, exclude_chat_id=None, ctx=None):
        query = query_excerpt(query)
        if cancelled(ctx) or not query:
            return RetrievalRoute("direct"), [], [], "none"
        started = time.perf_counter()
        basic = self.manager.rag_gate.evaluate_basic(query)
        try:
            matches = self.manager.graph.lookup(query) if basic.get("reason") != "trivial_conversation" else []
        except Exception as exc:
            print(f"[MEMORY] Graph lookup unavailable: {exc}")
            matches = []
        entity_match = any(row["score"] >= 10 for row in matches)
        route = route_query(query, basic, explicit=explicit, entity_match=entity_match)
        scores = " ".join(f"{key}={basic.get(key, 0):.3f}" for key in
                          ("memory", "social", "followup", "explicit_rag", "profile_topic", "confidence"))
        print(f"[RAG GATE] source={'explicit' if explicit else 'automatic'} basic_route={basic.get('route', '-')} "
              f"reason={basic.get('reason', '-')} {scores} personal={basic.get('personal', False)} "
              f"personal_fact={basic.get('personal_fact', False)} use_rag={basic.get('use_rag', False)} "
              f"force_rag={basic.get('force_rag', False)} thresholds=memory:0.55/social_margin:0.08/followup:0.80/profile:0.45", flush=True)
        print(f"[MEMORY ROUTER] mode={route.mode} graph={route.graph} episodic={route.episodic} "
              f"historical={route.historical} procedural={route.procedural} entity_matches={len(matches)} "
              f"best_entity_score={max((r['score'] for r in matches), default=0)} entity_threshold=10", flush=True)
        try:
            facts = self.manager.graph.search(query, exclude_chat_id=exclude_chat_id,
                                              history=route.historical) if route.graph else []
        except Exception as exc:
            print(f"[MEMORY] Graph recall unavailable: {exc}")
            facts = []
        # Structured lookup can miss aliases/implicit relationships; use
        # historical recall when the gate asked for memory and graph found none.
        needs_history = route.episodic or (route.graph and not facts and basic.get("use_rag"))
        reason = "layered_route" if route.episodic else "graph_miss" if needs_history else "not_requested"
        print(f"[RAG PLAN] graph_records={len(facts)} episodic={needs_history} reason={reason}", flush=True)
        episodes, mode = self._episodic(query, top_n=top_n, exclude_chat_id=exclude_chat_id, ctx=ctx) if needs_history and not cancelled(ctx) else ([], "structured" if route.graph else "none")
        if cancelled(ctx):
            return route, [], [], "cancelled"
        print(f"[RAG RESULT] mode={mode} graph_records={len(facts)} episodic_records={len(episodes)} "
              f"elapsed={time.perf_counter()-started:.3f}s", flush=True)
        return route, facts, episodes, mode

    def automatic(self, query, *, top_n=8, max_chars=12000, exclude_chat_id=None, ctx=None):
        route, facts, episodes, mode = self.retrieve(query, top_n=top_n,
                                                      exclude_chat_id=exclude_chat_id, ctx=ctx)
        knowledge, knowledge_tokens = pack([r for r in facts if r["kind"] != "procedure"], 1800)
        procedural, procedure_tokens = pack([r for r in facts if r["kind"] == "procedure"], 900)
        history, history_tokens = pack(episodes, max(1, min(3000, max_chars//4)))
        print(f"[RAG PACK] knowledge={len(knowledge)} ({knowledge_tokens} tokens) "
              f"procedures={len(procedural)} ({procedure_tokens} tokens) history={len(history)} ({history_tokens} tokens)", flush=True)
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
        print(f"[RAG PACK] source=explicit knowledge={len(knowledge)} history={len(memories)} estimated_tokens={used+n}", flush=True)
        return {"query": query_excerpt(query), "found": bool(knowledge or memories),
                "selection_mode": mode, "route": route.mode, "knowledge": knowledge,
                "memories": memories, "estimated_tokens": used+n,
                "truncated": len(knowledge)<len(facts) or len(memories)<len(episodes)}
