"""Read-only, bounded graph expansion for the adaptive memory controller."""
import heapq
import json
import math
import re
import time
from dataclasses import dataclass
from collections import Counter

from memory.knowledge_graph import normalize, key
from memory.graph_maintenance import _embedding_text

# Module policy and limits (preserve defaults unless intentionally tuning).
MIN_QUERY_TERM_CHARS = 2
EXACT_ENTITY_MATCH_SCORE = 10
LOOSE_SEED_MAX_SCORE = 0.65
LOOSE_SEED_BASE_SCORE = 0.25
LOOSE_SEED_SCORE_WEIGHT = 0.1
MIN_TOPICAL_SCORE = 0.35

STOP = set("""the what which how did do does can could would should have has had was
were are is be been with for about you your my mine our we me from and that
this these those into of to a an it on in by as or at remember recall memory
previous previously earlier past historical history before last talked
discussed hey hello please tell show find get know use using""".split())
MAX_CANDIDATES_PER_ENTITY = 64
MAX_RESULTS = 20
MAX_ALIAS_NAMES = 32
MAX_CANONICAL_VECTORS = 3
MAX_QUERY_TERMS = 12


@dataclass(frozen=True)
class TraversalPolicy:
    hops: int
    seeds: int
    fanout: int
    visits: int
    results: int
    threshold: float


POLICIES = {
    "direct": TraversalPolicy(0, 0, 0, 0, 0, 1),
    "working": TraversalPolicy(0, 0, 0, 0, 0, 1),
    "personal": TraversalPolicy(1, 2, 3, 6, 8, .34),
    "structured": TraversalPolicy(1, 3, 4, 12, 12, .32),
    "layered": TraversalPolicy(2, 4, 4, 24, 20, .27),
    "historical": TraversalPolicy(2, 4, 4, 24, 20, .26),
    "procedural": TraversalPolicy(3, 4, 4, 32, 20, .25),
    "deep_recall": TraversalPolicy(3, 6, 5, 40, 20, .24),
}


def policy_for(route):
    mode = route.mode
    if mode not in {"direct", "working", "deep_recall"}:
        mode = "procedural" if route.procedural else "historical" if route.historical else mode
    return mode, POLICIES[mode]


def terms(value):
    return {w for w in re.findall(r"[^\W_]+", normalize(str(value)))
            if len(w) >= MIN_QUERY_TERM_CHARS and w not in STOP}


def overlap(query, value):
    words = terms(value)
    return len(query & words) / max(1, min(len(query), len(words)))


def _cosine(a, b):
    if not a or len(a) != len(b):
        return None
    try:
        dot = sum(x*y for x, y in zip(a,b))
        denom = math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
        score = dot/denom if denom else None
        return max(0., min(1., score)) if score is not None and math.isfinite(score) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _vector(value):
    try:
        result = [float(v) for v in value]
        return result if result and all(math.isfinite(v) for v in result) else None
    except (TypeError, ValueError, OverflowError):
        return None


class GraphTraversal:
    """One query, one read transaction. No graph or maintenance writes."""
    def __init__(self, graph, query, route, *, matches, exclude_chat_id=None,
                 embed=None, cancel=None):
        self.graph, self.query, self.route = graph, query, route
        self.mode, self.policy = policy_for(route)
        self.matches, self.exclude, self.embed, self.cancel = matches, exclude_chat_id, embed, cancel
        self.words = set(sorted(terms(query), key=lambda w: (-len(w), w))[:MAX_QUERY_TERMS])
        self.stats = Counter()
        self.query_vector = None
        self.entity_semantic = {}
        self.aliases = {}
        self.cutoffs = {}

    def stopped(self):
        return self.cancel is not None and self.cancel.is_set()

    def _seeds(self, db):
        # Exact names/aliases outrank loose token overlaps. With an exact seed,
        # do not turn every matching predicate into an unrelated new root.
        # Without exact seeds, supplement with sourced predicate matches.
        seeds = {}
        for row in self.matches:
            ident = row["id"]
            mapped = db.execute("SELECT canonical_id FROM maintenance_entity_map WHERE id=?", (ident,)).fetchone()
            ident = mapped[0] if mapped else ident
            score = 1. if row["score"] >= EXACT_ENTITY_MATCH_SCORE else min(LOOSE_SEED_MAX_SCORE, LOOSE_SEED_BASE_SCORE + LOOSE_SEED_SCORE_WEIGHT*row["score"])
            seeds[ident] = max(seeds.get(ident, 0), score)
        if any(score >= 1. for score in seeds.values()):
            seeds = {ident: score for ident, score in seeds.items() if score >= 1.}
        if self.words and not any(score >= 1. for score in seeds.values()) and len(seeds) < self.policy.seeds:
            words = sorted(self.words)
            condition = " OR ".join("(instr('_'||a.predicate||'_','_'||?||'_')>0 OR (a.kind='procedure' AND instr(lower(a.value),?)>0))" for _ in words)
            for row in db.execute(f"""SELECT a.subject,a.predicate,a.value,a.kind
                FROM graph_assertion a WHERE ({condition})
                AND EXISTS (SELECT 1 FROM support s WHERE s.assertion_id IN (SELECT a.id UNION ALL SELECT id FROM maintenance_assertion_map WHERE canonical_id=a.id)
                    AND (? IS NULL OR s.chat_id<>?))
                ORDER BY a.id LIMIT 64""",
                [v for w in words for v in (w,w)]+[self.exclude,self.exclude]):
                score = max(overlap(self.words,row["predicate"]),
                    .7*overlap(self.words,row["value"]) if row["kind"]=="procedure" else 0)
                if score:
                    seeds.setdefault(row["subject"], .45+.30*score)
        return sorted(seeds.items(), key=lambda pair: (-pair[1], pair[0]))[:self.policy.seeds]

    def _names(self, db, ident, name):
        if ident not in self.aliases:
            self.aliases[ident] = [name] + [r[0] for r in db.execute(
                "SELECT DISTINCT alias FROM graph_alias WHERE entity_id=? ORDER BY alias LIMIT ?",
                (ident, MAX_ALIAS_NAMES))]
        return self.aliases[ident]

    def _semantic(self, db, ident):
        if self.query_vector is None:
            return None
        if ident in self.entity_semantic:
            return self.entity_semantic[ident]
        values = []
        # Reconstruct exactly the maintenance embedding input on demand,
        # using raw entities (including bounded canonical members). This
        # rejects stale vectors even before the next maintenance pass.
        raw = db.execute("""SELECT e.*,v.version,v.vector FROM entity e
            JOIN maintenance_embedding v ON v.id='entity:'||e.id
            WHERE e.id=? OR e.id IN (SELECT id FROM maintenance_entity_map WHERE canonical_id=?)
            ORDER BY e.id=? DESC,e.id LIMIT ?""", (ident,ident,ident,MAX_CANONICAL_VECTORS))
        for row in raw:
            aliases = [r[0] for r in db.execute(
                "SELECT DISTINCT alias FROM entity_alias WHERE entity_id=? ORDER BY alias LIMIT 5", (row["id"],))]
            claims = db.execute("""SELECT a.predicate,a.value,t.name target_name
                FROM assertion a LEFT JOIN entity t ON t.id=a.target
                WHERE a.subject=? OR a.target=? ORDER BY a.id LIMIT 5""", (row["id"],row["id"]))
            context = "; ".join(f"{r['predicate']} {str(json.loads(r['value']) if r['value'] is not None else r['target_name'])[:120]}"
                                for r in claims)
            content = _embedding_text("entity", dict(row, aliases=aliases, embedding_context=context))
            if row["version"] != key("chroma-onnx-minilm-l6-v2", content):
                self.stats["stale_vectors"] += 1
                continue
            try:
                score = _cosine(self.query_vector, _vector(json.loads(row["vector"])))
            except (ValueError, TypeError):
                score = None
            if score is not None:
                values.append(score)
        result = max(values) if values else None
        self.entity_semantic[ident] = result
        self.stats["semantic_hits" if result is not None else "lexical_fallbacks"] += 1
        return result

    def _incident(self, db, ident):
        # Candidate cap applies to assertions, not support rows. Prioritize
        # query-relevant fields over chronological insertion order.
        words = sorted(self.words)
        ranking = " + ".join("""(instr(lower(replace(a.predicate,'_',' ')),?)>0
            OR instr(lower(coalesce(a.value,'')),?)>0 OR instr(lower(
            CASE WHEN a.subject=? THEN coalesce(t.name,'') ELSE e.name END),?)>0)"""
            for _ in words) or "0"
        params = [v for w in words for v in (w,w,ident,w)]
        candidates = db.execute(f"""SELECT a.*,e.name subject_name,t.name target_name,
            ({ranking}) lexical_rank
            FROM graph_assertion a JOIN graph_entity e ON e.id=a.subject
            LEFT JOIN graph_entity t ON t.id=a.target
            WHERE (a.subject=? OR a.target=?) AND EXISTS (
                SELECT 1 FROM support s WHERE s.assertion_id IN (SELECT a.id UNION ALL SELECT id FROM maintenance_assertion_map WHERE canonical_id=a.id) AND (? IS NULL OR s.chat_id<>?))
            ORDER BY lexical_rank DESC, EXISTS (
                SELECT 1 FROM support s WHERE s.assertion_id IN
                    (SELECT a.id UNION ALL SELECT id FROM maintenance_assertion_map WHERE canonical_id=a.id)
                AND s.replaces=1 AND s.role='user' AND (? IS NULL OR s.chat_id<>?)
            ) DESC,a.id LIMIT ?""",
            [*params,ident,ident,self.exclude,self.exclude,self.exclude,self.exclude,MAX_CANDIDATES_PER_ENTITY]).fetchall()
        self.stats["candidates"] += len(candidates)
        if len(candidates) == MAX_CANDIDATES_PER_ENTITY:
            self.stats["candidate_cap_hits"] += 1
        for a in candidates:
            if self.stopped():
                return
            # Get the latest correction independently of candidate limits;
            # never resurrect a superseded property because its replacement
            # fell outside the neighborhood cap.
            scope = (a["subject"],a["predicate"])
            if a["kind"] == "property" and scope not in self.cutoffs:
                self.cutoffs[scope] = db.execute("""SELECT a.id,s.observed_at,s.turn,s.chat_id
                    FROM graph_assertion a JOIN support s ON s.assertion_id IN
                        (SELECT a.id UNION ALL SELECT id FROM maintenance_assertion_map WHERE canonical_id=a.id)
                    WHERE a.subject=? AND a.predicate=? AND a.kind='property'
                    AND s.role='user' AND s.replaces=1 AND (? IS NULL OR s.chat_id<>?)
                    ORDER BY s.observed_at DESC,s.turn DESC,s.chat_id DESC,a.id LIMIT 1""",
                    (*scope,self.exclude,self.exclude)).fetchone()
            cutoff = self.cutoffs.get(scope) if a["kind"]=="property" else None
            sources = [dict(s) for s in db.execute("""SELECT chat_id,turn,role,quote,observed_at,max(confidence) confidence
                FROM support WHERE assertion_id IN
                    (SELECT ? UNION ALL SELECT id FROM maintenance_assertion_map WHERE canonical_id=?)
                    AND (? IS NULL OR chat_id<>?)
                GROUP BY chat_id,turn,role,quote,observed_at
                ORDER BY observed_at DESC,turn DESC,chat_id DESC,role,quote LIMIT 4""",
                (a["id"],a["id"],self.exclude,self.exclude))]
            if not sources:
                continue
            if cutoff and a["id"] != cutoff["id"]:
                order = lambda x: (x["observed_at"],x["turn"],x["chat_id"])
                active = [s for s in sources if order(s) >= order(cutoff)]
                if not self.route.historical:
                    sources = active
                if not sources:
                    continue
                status = "active" if active else "historical"
            else:
                status = "active"
            yield dict(id=a["id"],subject=a["subject_name"],predicate=a["predicate"],
                       kind=a["kind"],object=a["target_name"] if a["target"] else json.loads(a["value"]),
                       subject_id=a["subject"],target_id=a["target"],status=status,sources=sources)

    def _score(self, db, row, ident, parent, depth):
        other = row["target_id"] if row["subject_id"] == ident else row["subject_id"]
        other_name = row["object"] if row["subject_id"] == ident else row["subject"]
        predicate = max(overlap(self.words,row["predicate"]),
                        overlap(self.words,row["object"]) if not other else 0.)
        name = max((overlap(self.words,n) for n in self._names(db,other,other_name)),default=0.) if other else 0.
        sem = self._semantic(db,other or ident)
        evidence = max((float(s["confidence"])*(.9 if s["role"]=="assistant" else 1)
                        for s in row["sources"]),default=0.)
        # Missing vectors renormalize lexical weights instead of treating
        # unknown semantics as a negative score. Depth and large hubs are
        # penalized separately; scores are heuristics, not probabilities.
        score = .25*predicate+.20*name+.15*parent+.05*evidence
        score = score+.35*sem if sem is not None else score/.65
        score -= .035*depth
        topical = max(predicate,name,sem or 0.)
        return score, topical, other

    @staticmethod
    def _path_edge(row):
        source = row["sources"][0]
        return {**{k: row[k] for k in ("id","subject","predicate","object")},
                "source": {k: source[k] for k in ("chat_id","turn","role")}}

    def run(self):
        started = time.perf_counter()
        p = self.policy
        results, visited, frontier = {}, set(), []
        seq = 0
        if not p.visits or self.stopped():
            return []
        with self.graph.connect() as db:
            db.execute("BEGIN")  # consistent projection and provenance snapshot
            seeds = self._seeds(db)
            self.stats["seeds"] = len(seeds)
            # Only embed once, and only when maintenance has cached vectors.
            if seeds and self.embed and not self.stopped() and p.hops >= 2 and db.execute(
                    "SELECT 1 FROM maintenance_embedding WHERE id LIKE 'entity:%' LIMIT 1").fetchone():
                try:
                    self.query_vector = _vector(self.embed(self.query))
                except Exception:
                    self.stats["embedding_error"] += 1
            for ident, score in seeds:
                heapq.heappush(frontier, (0,-score,seq,ident,[]))
                seq += 1
            while frontier and len(visited)<p.visits and not self.stopped():
                depth, neg, _, ident, path = heapq.heappop(frontier)
                if ident in visited:
                    continue
                visited.add(ident)
                self.stats["max_depth"] = max(self.stats["max_depth"],depth)
                candidates = []
                direct_answer = False
                incident = list(self._incident(db,ident))
                hub_penalty = min(.10, max(0,len(incident)-16)*.003)
                for row in incident:
                    if self.stopped():
                        break
                    rel = row["kind"] == "relationship"
                    claim_depth = depth+int(rel)
                    if claim_depth>p.hops:
                        continue
                    score, topical, other = self._score(db,row,ident,-neg,claim_depth)
                    if rel:
                        score -= hub_penalty
                    # Include seed context at lower rank; deeper claims require
                    # actual query/path relevance, not recency alone.
                    if depth==0 or score>=p.threshold:
                        item = dict(row,graph_depth=claim_depth,graph_path=path)
                        item.pop("subject_id"); item.pop("target_id")
                        prior = results.get(row["id"])
                        if prior is None or (claim_depth, -score) < (prior[1]["graph_depth"], -prior[0]):
                            results[row["id"]] = (score,item)
                    # A precise single-seed personal/structured lookup can
                    # stop at zero hops if an active property covers the
                    # meaningful query terms. Never apply to historical,
                    # procedural, multi-seed, or deep recall.
                    if (depth==0 and len(seeds)==1 and self.mode in {"personal","structured"}
                        and not self.route.historical and not self.route.procedural
                        and row["kind"]=="property" and row["status"]=="active"
                        and self.words and terms(row["predicate"]) & self.words
                        and self.words <= (terms(row["predicate"]) | terms(row["object"]) |
                            set().union(*(terms(n) for n in self._names(db,ident,row["subject"]))))):
                        direct_answer = True
                    if (rel and other not in visited and other != ident and
                        score>=p.threshold and topical>=MIN_TOPICAL_SCORE):
                        candidates.append((score,other,self._path_edge(row)))
                    elif rel:
                        self.stats["pruned_edges"] += 1
                if direct_answer:
                    self.stats["direct_sufficient"] += 1
                    results = {k:v for k,v in results.items() if v[1]["kind"]!="relationship"}
                    continue
                neighbors = set()
                for score,other,edge in sorted(candidates,key=lambda x:(-x[0],x[1],x[2]["id"])):
                    if other in neighbors:
                        continue
                    neighbors.add(other)
                    heapq.heappush(frontier,(depth+1,-score,seq,other,[*path,edge]))
                    seq += 1
                    if len(neighbors)>=p.fanout:
                        break
        selected = [v[1] for v in sorted(results.values(),key=lambda v:(-v[0],v[1]["graph_depth"],v[1]["id"]))[:min(MAX_RESULTS,p.results)]]
        reason = ("cancelled" if self.stopped() else "visit_cap" if frontier else
                  "direct_evidence_sufficient" if self.stats["direct_sufficient"] else "frontier_exhausted")
        print(f"[GRAPH TRAVERSAL] policy={self.mode} max_hops={p.hops} seed_cap={p.seeds} fanout={p.fanout} "
              f"visit_cap={p.visits} seeds={self.stats['seeds']} visited={len(visited)} "
              f"visited_depth={self.stats['max_depth']} result_depth={max((r['graph_depth'] for r in selected),default=0)} candidates={self.stats['candidates']} "
              f"candidate_cap_hits={self.stats['candidate_cap_hits']} pruned={self.stats['pruned_edges']} "
              f"semantic_query={self.query_vector is not None} semantic_hits={self.stats['semantic_hits']} lexical_fallbacks={self.stats['lexical_fallbacks']} "
              f"stale_vectors={self.stats['stale_vectors']} embedding_error={self.stats['embedding_error']} "
              f"threshold={p.threshold:.2f} selected={len(selected)} stop={reason} direct_sufficient={self.stats['direct_sufficient']} "
              f"elapsed={time.perf_counter()-started:.3f}s",flush=True)
        return [] if self.stopped() else selected
