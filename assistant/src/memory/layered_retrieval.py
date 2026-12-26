"""One bounded retrieval policy for prompt-time and explicit memory recall."""
import json
import math
import re
import time
from dataclasses import dataclass

from tools.estimate_tokens import estimate_tokens
from tools.retrieval_limits import DEFAULT_RECALL_TOKENS, MAX_RECALL_TOKENS, valid_recall_budget, recall_budget_error
from resources.ettin_reranker import relevance_threshold
from memory.graph_maintenance import profile_redundant_ids
from memory.graph_traversal import GraphTraversal

MAX_RERANK_CANDIDATES = 24
MAX_PACKED_EPISODES = 6
RERANK_EXCERPT_CHARS = 2000

MAX_RETRIEVAL_CHARS = 12000
RERANK_TOP_N = 8
EPISODIC_CONVERSATION_LIMIT = 5
EPISODIC_TURNS_PER_CONVERSATION = 6
EXPLICIT_MEMORY_TOKEN_CAP = MAX_RECALL_TOKENS
STANDARD_LAYER_WEIGHTS = [45, 20, 35]
HISTORICAL_LAYER_WEIGHTS = [30, 10, 60]
PROCEDURAL_LAYER_WEIGHTS = [30, 35, 35]
MAX_PACKED_SOURCES = 2
EPISODE_TRIM_FACTOR = 0.7

# Module policy and limits (preserve defaults unless intentionally tuning).
QUERY_EXCERPT_CHARS = 6000
MAX_EPISODE_CHARS = 6000
MIN_TRUNCATED_RECORD_TOKENS = 200
MAX_ALTERNATE_PROVENANCE = 3
MAX_RAW_MEMORY_CHARS = 4000
EXACT_ENTITY_MATCH_SCORE = 10
PERSONAL_RECALL_TOKENS = 512
STRUCTURED_RECALL_TOKENS = 1280
DEEP_RECALL_TOKENS = 5700
HISTORICAL_RECALL_TOKENS = 4500
PROCEDURAL_RECALL_TOKENS = 4000
LAYERED_RECALL_TOKENS = 3000
EPISODIC_FALLBACK_TOKENS = 1500
EPISODIC_MAX_TOKENS = 3000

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


def query_excerpt(query, cap=QUERY_EXCERPT_CHARS):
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
        return RetrievalRoute("structured", True, False, procedural, historical)
    if basic.get("use_rag"):
        return RetrievalRoute("layered", True, True, procedural, historical)
    if PERSONAL.search(query) and not procedural:
        return RetrievalRoute("personal", True, False, procedural, historical)
    return RetrievalRoute("direct")


def cancelled(ctx):
    return ctx is not None and ctx.cancel_event.is_set()


def pack(rows, token_budget, *, max_record_chars=MAX_EPISODE_CHARS):
    """Keep source labels intact; never emit half a JSON record."""
    out, used = [], 0
    for row in rows:
        record = dict(row)
        # A single long historical turn should not exclude all other evidence.
        if "text" in record:
            original = str(record["text"])
            record["text"] = original[:max_record_chars]
            if len(original) > max_record_chars:
                record["truncated"] = True
        if "sources" in record:
            record["sources"] = record["sources"][:MAX_PACKED_SOURCES]
        cost = estimate_tokens(json.dumps(record, ensure_ascii=False))
        if used + cost > token_budget:
            if "text" in record and token_budget - used >= MIN_TRUNCATED_RECORD_TOKENS:
                original = record["text"]
                record["text"] = original[:max(0, int(len(original)*(token_budget-used)/max(1,cost)*EPISODE_TRIM_FACTOR))]
                record["truncated"] = True
                cost = estimate_tokens(json.dumps(record, ensure_ascii=False))
            if used + cost > token_budget or not record.get("text", "x"):
                continue
        out.append(record)
        used += cost
    return out, used


@dataclass(frozen=True)
class MemoryBudget:
    total: int
    knowledge: int
    procedures: int
    history: int


def adaptive_budget(route, facts, episodes, *, max_chars=MAX_RETRIEVAL_CHARS):
    """Bound extra retrieved context, not the existing profile/notebook/live chat."""
    if route.mode in {"direct", "working"}:
        return MemoryBudget(0, 0, 0, 0)
    if route.mode == "personal":
        total = PERSONAL_RECALL_TOKENS
    elif route.mode == "structured":
        total = STRUCTURED_RECALL_TOKENS
    elif route.mode == "deep_recall":
        total = DEEP_RECALL_TOKENS
    elif route.historical:
        total = HISTORICAL_RECALL_TOKENS
    elif route.procedural:
        total = PROCEDURAL_RECALL_TOKENS
    else:
        total = LAYERED_RECALL_TOKENS
    # A graph miss can invoke episodic fallback even on a cheap route.
    if episodes and route.mode in {"personal", "structured"}:
        total = max(total, EPISODIC_FALLBACK_TOKENS)
    available = [any(r["kind"] != "procedure" for r in facts),
                 any(r["kind"] == "procedure" for r in facts), bool(episodes)]
    if not any(available):
        return MemoryBudget(total, 0, 0, 0)
    weights = STANDARD_LAYER_WEIGHTS if not route.historical else HISTORICAL_LAYER_WEIGHTS
    if route.procedural:
        weights = PROCEDURAL_LAYER_WEIGHTS
    denominator = sum(w for w, present in zip(weights, available) if present)
    parts = [total*w//denominator if present else 0 for w, present in zip(weights, available)]
    parts[2] = min(parts[2], max(0, min(EPISODIC_MAX_TOKENS, max_chars//4)))
    return MemoryBudget(total, *parts)


def unique_episodes(episodes, graph_records, *, historical=False):
    """Drop exact duplicates only, never remove a turn for one matching excerpt.

    The turn index is positional in FTS/Chroma but logical in graph provenance;
    use exact chat ID, role and verbatim message coverage instead of comparing
    those incompatible indices.
    """
    if historical:
        return episodes, 0
    quotes = set()
    for row in graph_records:
        for source in row.get("sources", []):
            quote = source.get("quote", "").strip()
            if quote:
                quotes.add((str(source.get("chat_id")), source.get("role"), quote))
    seen, result = {}, []
    for row in episodes:
        content = str(row.get("text", "")).strip()
        # Full exact text only. Retain different wording or partial overlap.
        if content in seen:
            # Keep alternate provenance for identical retrieved text, without
            # duplicating the whole episode in the prompt.
            previous = seen[content]
            source = {k: row[k] for k in ("chat_id","turn_id","turn_index") if k in row}
            if source and len(previous.get("also_from", [])) < MAX_ALTERNATE_PROVENANCE:
                previous.setdefault("also_from", []).append(source)
            continue
        parts = re.split(r"(?m)^(User|Assistant):[ 	]*", content)
        covered = (len(parts) >= 3 and not parts[0].strip() and
                   all((str(row.get("chat_id")), parts[i].lower(), parts[i+1].strip()) in quotes
                       for i in range(1, len(parts), 2)))
        if covered:
            continue
        selected = dict(row)
        seen[content] = selected
        result.append(selected)
    return result, len(episodes)-len(result)


def _pack_adaptive(budget, facts, episodes, *, historical=False, max_chars=MAX_RETRIEVAL_CHARS):
    # Allocate spare graph/procedure headroom to the remaining structured
    # records; history stays within its independent character-derived cap.
    knowledge_rows = [r for r in facts if r["kind"] != "procedure"]
    procedure_rows = [r for r in facts if r["kind"] == "procedure"]
    knowledge, kt = pack(knowledge_rows, budget.knowledge)
    procedural, pt = pack(procedure_rows, budget.procedures + max(0, budget.knowledge-kt))
    knowledge, kt = pack(knowledge_rows, budget.knowledge + max(0, budget.procedures-pt))
    episode_rows, removed = unique_episodes(episodes, knowledge+procedural, historical=historical)
    history, ht = pack(episode_rows[:MAX_PACKED_EPISODES], min(max(0, min(EPISODIC_MAX_TOKENS, max_chars//4)),
        budget.history + max(0, budget.knowledge + budget.procedures - kt - pt)))
    # When episodes are absent or short, transfer unused total budget to
    # structured facts while staying below the combined ceiling.
    spare = max(0, budget.total-kt-pt-ht)
    if spare and len(knowledge) < len(knowledge_rows):
        knowledge, kt = pack(knowledge_rows, kt+spare)
    spare = max(0, budget.total-kt-pt-ht)
    if spare and len(procedural) < len(procedure_rows):
        procedural, pt = pack(procedure_rows, pt+spare)
    return knowledge, kt, procedural, pt, history, ht, removed


class MemoryRetrievalController:
    def __init__(self, manager, background):
        self.manager = manager
        self.background = background

    def _episodic(self, query, *, top_n, exclude_chat_id, ctx):
        started = time.perf_counter()
        candidates = self.manager.get_memory_candidates_detailed(
            query, conversation_limit=EPISODIC_CONVERSATION_LIMIT, turns_per_conversation=EPISODIC_TURNS_PER_CONVERSATION,
            exclude_chat_id=exclude_chat_id)[:MAX_RERANK_CANDIDATES]
        rrf_scores = ",".join(f"{float(c.get('rrf', 0)):.5f}" for c in candidates) or "-"
        print(f"[RAG RRF] candidates={len(candidates)} "
              f"scores={rrf_scores} elapsed={time.perf_counter()-started:.3f}s", flush=True)
        if not candidates or cancelled(ctx):
            return [], "cancelled" if cancelled(ctx) else "empty"
        docs = []
        for candidate in candidates:
            value = candidate["text"]
            if len(value) > MAX_RAW_MEMORY_CHARS:
                value = value[:RERANK_EXCERPT_CHARS] + "\n[...omitted...]\n" + value[-RERANK_EXCERPT_CHARS:]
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

    def retrieve(self, query, *, explicit=False, top_n=RERANK_TOP_N, exclude_chat_id=None, ctx=None):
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
        entity_match = any(row["score"] >= EXACT_ENTITY_MATCH_SCORE for row in matches)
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
            facts = GraphTraversal(
                self.manager.graph, query, route, matches=matches,
                exclude_chat_id=exclude_chat_id,
                embed=getattr(self.manager, "graph_query_embedding", None),
                cancel=ctx.cancel_event if ctx is not None else None,
            ).run() if route.graph and not cancelled(ctx) else []
        except Exception as exc:
            print(f"[MEMORY] Adaptive graph recall unavailable: {exc}")
            try:
                facts = self.manager.graph.search(query, exclude_chat_id=exclude_chat_id,
                    history=route.historical) if route.graph and not cancelled(ctx) else []
            except Exception as fallback_exc:
                print(f"[MEMORY] Graph fallback unavailable: {fallback_exc}")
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

    def automatic(self, query, *, top_n=RERANK_TOP_N, max_chars=MAX_RETRIEVAL_CHARS, exclude_chat_id=None, ctx=None):
        route, facts, episodes, mode = self.retrieve(query, top_n=top_n,
                                                      exclude_chat_id=exclude_chat_id, ctx=ctx)
        profile_summary = self.manager.get_profile_summary(include_alternatives=False)
        removed_profile = 0
        # Profile is always injected; only approved, current exact-equivalence
        # links may suppress redundant graph facts, never historical recall.
        if facts and profile_summary and not route.historical and not route.procedural and route.mode != "deep_recall":
            try:
                profile = getattr(self.manager, "profile_cache", {})
                redundant = profile_redundant_ids(self.manager.graph, profile) if profile else set()
                filtered = [r for r in facts if r.get("id") not in redundant or r.get("status") != "active"]
                removed_profile = len(facts)-len(filtered)
                facts = filtered
            except Exception:
                # Failure to inspect maintenance links must not lose knowledge.
                pass
        budget = adaptive_budget(route, facts, episodes, max_chars=max_chars)
        knowledge, knowledge_tokens, procedural, procedure_tokens, history, history_tokens, removed = _pack_adaptive(
            budget, facts, episodes, historical=route.historical, max_chars=max_chars)
        print(f"[RAG PACK] budget={budget.total} initial_allocation={budget.knowledge}/{budget.procedures}/{budget.history} actual={knowledge_tokens+procedure_tokens+history_tokens} "
              f"knowledge={len(knowledge)} ({knowledge_tokens} tokens) procedures={len(procedural)} ({procedure_tokens} tokens) "
              f"history={len(history)} ({history_tokens} tokens) profile_duplicates={removed_profile} episode_duplicates={removed}", flush=True)
        return {"history": [json.dumps(r, ensure_ascii=False) for r in history],
                "knowledge": json.dumps(knowledge, ensure_ascii=False) if knowledge else "",
                "procedural": json.dumps(procedural, ensure_ascii=False) if procedural else "",
                "profile_summary": profile_summary,
                "route": route.mode, "selection_mode": mode}

    def explicit(self, query, *, max_memory_tokens=DEFAULT_RECALL_TOKENS, ctx=None, exclude_chat_id=None):
        if not valid_recall_budget(max_memory_tokens):
            return recall_budget_error("max_memory_tokens")
        budget = max_memory_tokens
        route, facts, episodes, mode = self.retrieve(query, explicit=True, ctx=ctx,
                                                     exclude_chat_id=exclude_chat_id)
        if cancelled(ctx):
            return {"error": "Request cancelled."}
        # Explicit queries may retrieve longer source passages than automatic
        # RAG. Keep the caller's cap on estimated returned evidence.
        record_chars = budget * 4
        knowledge, used = pack(facts, budget//2 if episodes else budget, max_record_chars=record_chars)
        episode_rows, removed = unique_episodes(episodes, knowledge, historical=route.historical)
        memories, n = pack(episode_rows, budget-used, max_record_chars=record_chars)
        # Reallocate spare episode budget without exceeding the caller ceiling.
        knowledge, used = pack(facts, budget-n, max_record_chars=record_chars)
        print(f"[RAG PACK] source=explicit budget={budget} knowledge={len(knowledge)} history={len(memories)} estimated_tokens={used+n} episode_duplicates={removed}", flush=True)
        return {"query": query_excerpt(query), "found": bool(knowledge or memories),
                "selection_mode": mode, "route": route.mode, "knowledge": knowledge,
                "memories": memories, "requested_tokens": budget, "estimated_tokens": used+n,
                "truncated": len(knowledge)<len(facts) or len(memories)<len(episode_rows)
                    or any(r.get("truncated") for r in knowledge+memories),
                "duplicates_removed": removed}
