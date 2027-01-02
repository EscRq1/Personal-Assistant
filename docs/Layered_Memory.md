# Layered memory and Observer knowledge graph

The previous Chroma chat archive, turn collection, FTS5 index, RRF fusion,
profile cache, notebook, current-chat search, bounded raw working memory and task harness
remain in place. This change adds a logical memory controller and an independent
SQLite knowledge graph rather than migrating archived conversations.

## Prompt-time retrieval and preload

After a real /ask request has reserved the conversation and imported its inputs,
`Main.process_query` (after image preparation) starts two blocking workers via
`memory.preparation.prepare_turn`:

1. Select the actual requested alias and acquire its inference weights under the
   existing ResourceManager lock.
2. Run permitted memory recall on CPU and read the personal profile.

The workers are joined before initial prompt construction and before starting
generation. They do not acquire each other's locks. If the model is already
resident the load branch is a cheap adoption. A slow CPU recall can still extend
time to first token if it outlasts loading. Cancellation signals both workers;
physical load/recall must unwind before the generation slot is released.
Native engine cancellation retains the existing process-level behavior. No
query-dependent RAG is triggered at application startup or by capability previews.

`[TIMING] parallel memory preparation/model load` measures the join latency;
`[TIMING] prompt prep` is now measured from a real timestamp even with RAG off.
The main loop's tool schema and agentic execution controllers are unchanged.
An append during loading follows the existing update mechanism; initial
automatic recall is for the original input, not a new recall for every append.

## CPU resident models

`resources.background_model_manager.BackgroundModelManager` lazily loads the
cached Ettin 32M INT8 reranker on the first hybrid recall, serializes CPU
requests, retains it in RAM across assistant/Observer model switches and
releases it at backend shutdown. It intentionally has no GPU resource
dependency. The published quantized ONNX backbone is approximately 32 MB,
excluding the tokenizer, scoring head and runtime buffers. ONNX Runtime runs the published INT8 backbone directly; NumPy applies the
original CLS pooling, dense/GELU, LayerNorm and final dense scoring layers
from the published safetensors files. No Sentence Transformers or Optimum
installation is required, and no sigmoid is applied to raw scores.

The full setup installs the ONNX dependency and attempts to cache the model.
To upgrade an existing venv without rerunning full setup:

```bash
.venv/bin/python -m pip install onnxruntime safetensors
.venv/bin/python assistant/src/resources/ettin_reranker.py --download
```

This explicit download also checks that the model scores a simple relevant
passage highest and reports three warmed 24-pair timings. Omitting
`--download` repeats the smoke benchmark offline. The existing Transformers and Hugging Face Hub packages handle tokenization
and downloading. Do not reinstall all requirements just to update the reranker.
Runtime recall always uses cached files, never exports an FP32 model or downloads weights.

| Environment variable | Default | Role |
|---|---|---|
| `ASSISTANT_RERANK_VARIANT` | `avx512_vnni` | Published INT8 ONNX artifact; use `avx2`, `avx512` or `arm64` for other CPUs and rerun the download. |
| `ASSISTANT_RERANK_THREADS` | 4 | ONNX intra-op threads, bounded by CPU count; no global PyTorch thread change. |
| `ASSISTANT_RERANK_BATCH_SIZE` | 8 | Documents per batch (1–24); cancellation checked between batches. |
| `ASSISTANT_RERANK_MAX_LENGTH` | 512 | Combined query/document token cap (64–7999); longer pairs are truncated. |
| `ASSISTANT_RERANK_THRESHOLD` | 5.0 | Provisional **raw** score cutoff; not a probability or calibrated relevance measure. |

ONNX thread spinning is disabled and inference uses the CPU provider.
Missing weights or failed inference fall back to at most three RRF candidates.
Successful low-relevance results do not trigger irrelevant fallback injection.
Ettin is trained for English; verify quality on other languages and long
technical records. No database or vector index migration is required.
Real CPU latency, accuracy and local score cutoff require workstation testing.

## Layered retrieval

| Layer | Stored data and retrieval |
|---|---|
| Working | Recent raw turns, archived canonical turns, current-chat FTS and active task state |
| Personal | Existing profile cache and notebook |
| Episodic | Existing Chroma/FTS5 turns and weighted RRF |
| Semantic | New source-backed SQLite entity/property/relation records |
| Procedural | Graph procedure assertions describing reported reusable solutions |

The deterministic `MemoryRetrievalController` routes direct/social,
current-context, personal/structured, layered and deep/explicit recall.
Exact personal fact recall can skip neural reranking. When episodic retrieval
is needed, the existing hybrid candidate generator runs, with at most 24
candidates passed to CPU Ettin. Explicit `memory_call` uses this same
controller instead of switching to Observer. Long prompts use a bounded
query excerpt rather than disabling RAG. Memory injection uses an adaptive route-specific combined budget (see below);
explicit caller total remains capped at 10000 approximate tokens. Archived source IDs and role labels are
retained. Assistant-sourced assertions are reports, not verified results.
Graph/property retrieval uses the backend adaptive traversal controller described
below. It expands canonical, source-backed relationships within route-specific
limits; no LLM chooses the traversal or switches model residency.

The Extended RAG setting controls **automatic** prompt-time graph and
historical recall independently of the Memory retrieval tool setting.
The Memory retrieval tool setting grants explicit `memory_call` access;
otherwise the assistant must obtain current-turn approval. Turning Extended
RAG off does not revoke an explicit grant. Personal memory, current chat
and notebook remain available under existing rules. No Observer calls are
made on this recall path.

### Raw working memory and explicit recall

The foreground chat no longer runs Observer-based rolling summarization. The working window contains up to 12 recent raw turns with an estimated 10,000-token prompt cap. Older turns move to the canonical in-memory archive; a single oversized latest turn is retained intact in storage and excerpted only for prompt display. A model-visible note explains how to recover archived or clipped turns. The existing FTS5 index still sees **all** canonical turns, and normal per-turn checkpoints persist the full transcript. Restoring old chats ignores their legacy compaction boundary and rebuilds the raw window directly from original turns. Legacy metadata remains in storage for compatibility but is never injected. No memory-compaction lock or background Observer request can block a new turn.

The main model chooses an explicit estimated evidence cap for each recall tool:

| Tool | Budget argument | Minimum | Maximum |
| --- | --- | ---: | ---: |
| `memory_call` | `max_memory_tokens` | 500 | 24000 |
| `search_current_chat` | `tokens` | 500 | 24000 |
| `get_chat_turn` | `max_tokens` | 500 | 24000 |

A 4,000-token default is retained for legacy callers; the static tool schemas request the explicit argument. Values outside the allowed range are rejected. The cap covers estimated returned evidence, not the small response metadata envelope or exact engine-specific tokenizer counts. A focused fact may need 500–2,000 tokens; retrieval of several historical turns may need 4,000–8,000; large code or extensive history may justify 12,000–24,000. The budget is a ceiling, not a target. Explicit historical recall permits longer text passages than automatic RAG, without raising the existing candidate/rerank limits. Returned records can be truncated or skipped with flags; increase the cap or narrow the query. Use current-chat FTS or direct turn retrieval for active-chat details, not cross-chat recall.

Automatic layered RAG retains its adaptive limits and CPU Ettin reranker. Explorers retain their smaller internal recall cap for the 64K slot. Observer still handles final chat titles, profile facts, graph extraction and scheduled graph maintenance (including the existing defer setting). Direct web compression is a separate policy and is not changed.

## Adaptive graph traversal

The memory controller passes its chosen route, lexical seed matches, historical
flag, excluded live chat and cancellation event to `memory/graph_traversal.py`.
The subsystem runs on CPU, in a consistent SQLite read transaction. It does
not alter the graph, call Observer, change tool schemas, or invoke a GPU model.
Both automatic RAG and explicit `memory_call` use this same traversal.
The browser/Observer's existing `lookup`, `inspect` and `search` methods
remain available; a traversal exception falls back to bounded legacy search.

| Policy | Max relationship hops | Seeds | Neighbors per entity | Visited entities | Returned assertions | Expansion score floor |
|---|---:|---:|---:|---:|---:|---:|
| Direct / working | 0 | 0 | 0 | 0 | 0 | — |
| Personal | 1 | 2 | 3 | 6 | 8 | 0.34 |
| Structured | 1 | 3 | 4 | 12 | 12 | 0.32 |
| Layered | 2 | 4 | 4 | 24 | 20 | 0.27 |
| Historical | 2 | 4 | 4 | 24 | 20 | 0.26 |
| Procedural | 3 | 4 | 4 | 32 | 20 | 0.25 |
| Deep / explicit | 3 | 6 | 5 | 40 | 20 | 0.24 |

These are ceilings, not a requirement to use all hops. Historical/procedural
flags specialize ordinary routes; deep recall retains its own policy. The
initial values are centralized in `POLICIES` for later tuning.

1. Exact canonical names/aliases seed the traversal. When an exact match
   exists, weak names and generic predicate matches do not introduce unrelated
   roots. Otherwise weaker lexical matches and sourced predicate/procedure
   matches can fill the bounded seed pool.
2. The frontier processes shallow paths first and higher scores first within
   each depth. Incoming and outgoing relationships may be followed; properties
   and procedures are terminal records rather than graph edges. A seed property
   costs zero hops. A relationship costs one hop.
3. For every visited entity, SQL selects at most 64 incident assertions,
   prioritizing matching predicate/object/neighbor fields. Each assertion
   retains up to four distinct eligible supports; current-chat evidence is
   excluded, including from edges and correction cutoffs. Current queries
   suppress superseded properties; historical queries retain historical status.
   Canonical aliases, cycles and duplicate outgoing neighbors cannot multiply
   the number of expansions.
4. Rank candidates using query/predicate or property-value overlap (25%),
   neighbor name/alias overlap (20%), parent path relevance (15%), source
   confidence/role (5%) and cached entity embedding similarity (35%). Without
   a usable vector, normalize the lexical/evidence weights over their 65%
   total. A depth penalty of 0.035 per relationship hop and a hub penalty up
   to 0.10 discourage distant and broad unrelated neighborhoods. These scores
   are heuristics, not probabilities. Expansion also requires topical
   relevance of at least 0.35. Rank all admitted results before final selection;
   do not terminate only because early results fill the result cap.
5. A precise single-seed personal/structured query whose active property covers
   the meaningful query terms can finish at depth zero without expanding
   neighbors. Otherwise stop when no eligible frontier remains, the visit cap
   is reached, or the request is cancelled. The existing token packer still
   enforces the independent per-layer injection budgets.
6. Deeper records carry `graph_depth` and compact `graph_path` entries
   with relationship assertion IDs, direction as stored (subject/predicate/
   object), and source chat/turn/role. Each returned claim retains its own
   original source quotes. Path metadata is included in token estimates.

For routes permitting two or more hops, an existing maintenance embedding
cache can enable one CPU MiniLM query embedding per recall. A lazily retained
CPU ONNX session uses the existing Chroma model files only if the expected
local files are present; failed/unavailable embedding falls back to lexical
retrieval. No embedding job or graph maintenance is triggered by recall.
Cached vectors are checked against the exact current maintenance embedding
text (including bounded alias and incident-claim context), and dimensions/
finite values are validated; missing or stale entries are ignored. Up to
three cached raw members of a canonical entity may contribute. This enables
gradual semantic coverage as the Observer maintenance backlog clears,
without waiting for full graph embedding. It adds one CPU session when
semantic traversal is first used, not a new GPU-resident model. The existing
Ettin reranking path remains dedicated to episodic candidates.

Terminal logs include `[GRAPH TRAVERSAL]` with policy, hop/seed/fanout/visit
caps, actual visited depth and result depth, candidate counts, pruning,
cache hits/stale/fallback counts, threshold, termination reason, and elapsed
time. Private query strings and source text are not printed. Legacy search
fallback is logged explicitly. These initial policies need tuning from real
retrieval quality and latency; SQL candidate output is bounded, but query
planning/scan cost still depends on graph size. The canonical-map indexes
are added in place when SQLite opens the graph. No chat re-migration is needed.

### Adaptive memory injection

Routing still selects which layers are retrieved; the packing controller now
allocates a combined **additional retrieval** budget based on the selected
route and the actual layers with results. The existing profile, notebook,
working chat and task state are not removed or charged against this budget.

| Automatic route | Combined approximate token ceiling |
|---|---:|
| Direct / working | 0 |
| Personal | 512 |
| Structured | 1,280 |
| Graph-miss episodic fallback on a cheap route | 1,500 |
| Layered | 3,000 |
| Layered procedural | 4,000 |
| Layered historical | 4,500 |
| Deep recall | 5,700 |

Initial allocation weights are semantic/procedure/history 45/20/35,
historical 30/10/60, and procedural 30/35/35; absent layers receive zero.
Unused headroom can move between layers. Automatic history retains its
existing maximum 3,000 approximate tokens, character-based cap and six
records. Explicit recall respects the caller's 0–10,000 token budget.
All budgets are estimates, not the provider tokenizer's exact count.
The controller retains full JSON records, truncates long text with a flag,
and logs the initial allocation, total packed estimate and duplicate counts.

Exact duplicate episodes are folded with bounded alternate source references.
A graph-sourced turn is omitted only when all its role-labelled message
contents are exactly covered by already packed graph source quotes from
that chat. A matching fragment does not suppress a longer turn. The graph's
logical turn number and FTS positional turn index are deliberately not
treated as identical. Historical recall preserves repeated source chronology.
Observer-approved current profile/graph equivalences may suppress identical
active graph facts in non-historical, non-procedural automatic recall;
explicit/deep recall keeps the original graph evidence. The raw archive,
profile fields and user notebook are never deleted or rewritten by packing.

### Routing diagnostics

The gate uses word/phrase matching (not arbitrary substrings), real prefix
follow-ups, personal/profile facts and explicit historical phrases. Ordinary
questions *about* RAG are not explicit recall requests. Known graph entity
matches can start cheap structured recall even when the old long-term gate
would skip it. Personal fact queries try graph recall first; a miss falls back
to episodic recall when the basic gate requested memory. Historical/procedural
memory intent uses layered recall. Simple generic questions and greetings
avoid the heavy pipeline. The RRF candidate policy is unchanged; the raw Ettin score uses its own configurable cutoff.

Each allowed automatic or explicit recall prints the following diagnostics
without the raw prompt or recalled text:
- `[RAG AUTO]`: allowed or skipped (including Extended RAG off); CPU recall
  runtime and whether the gate was reached.
- `[RAG GATE]`: basic route, reason, heuristic memory/social/follow-up/explicit/
  profile scores, confidence, personal flags and thresholds. These scores
  are deterministic heuristics, not calibrated probabilities.
- `[MEMORY ROUTER]`: chosen layer, exact entity score, graph/history decision.
- `[RAG PLAN]`: graph result count and episodic fallback reason.
- `[RAG RRF]`, `[RAG RERANK]`: candidate counts, numeric scores, elapsed times
  and the configured raw Ettin cutoff (initially 5.0). Missing CPU weights use existing bounded RRF fallback.
- `[RAG RESULT]`, `[RAG PACK]`: selected records, approximate packed tokens and time.
- `[RAG INJECT]`: actual history record count (maximum six in the main prompt),
  graph/procedural/profile character counts; this runs after both CPU recall
  and model preload have joined, before assistant generation.

A fast answer cannot race past an unfinished automatic recall. A direct
route, disabled automatic recall, zero candidates, or negative reranking can
legitimately yield no retrieved records.

## Graph storage and finalization

`assistant/memory_db/knowledge_graph.sqlite3` is a separate transactional
store; no Chroma migration or eager historical reprocessing. Tables represent
canonical entities, source-backed aliases, typed assertions, supporting
conversation/turn/role/quote records, and finalized turn-hash prefixes.
Entity resolution uses normalized name + type; aliases can be looked up
and Observer is instructed to reuse canonical names. No fuzzy entity merge.
Relationships are represented by assertion target IDs. Properties and procedure
descriptions are scalar values. Every accepted assertion requires a real
verbatim source quote in the specified archived turn and role; confidence is
an Observer-proposed heuristic, not a verified probability.

Existing defer policy is unchanged: normal leaving finalizes, deferred leaving
checkpoints, shutdown and startup recovery finalize pending chats. A language
model is not run to update graph knowledge on every message. The same Observer
model used for chat finalization receives a separate bounded toolkit:
`lookup_entities`, `inspect_entity`, `submit_knowledge`, `resolve_conflict`,
`finish_finalization`. Main assistant and workers do not receive these tools.
Backend validates arguments, local entity references, types, source quotes and
correction permissions. Observer receives numbered verbatim source passages
(up to 450 characters each) and cites a source_id rather than retyping quotes.
The backend resolves exact turn/role/quote into the original storage format.
Legacy explicit quotes still require exact validation. Known IDs returned by
lookup_entities may be referenced directly. Invalid assertions in a mixed
batch are rejected individually with their index and error; valid claims
are staged, and unsupported optional aliases are omitted and counted.
The Observer may repair rejected claims or explicitly finish with the valid
subset. A wholly invalid submission consumes the existing correction budget.
At most eight tool calls execute per response. For batches of up to 64 calls,
overflow receives explicit non-executed deferred tool receipts (without
spending the correction budget); the conversation retains a matched response
for every tool ID. Larger responses are not admitted or executed, and the
Observer is prompted for a smaller batch within the existing round budget.
JSON fallback has bounded repairs.
Each chunk permits lookup/inspection only during its first three inference
rounds; identical read requests are cached. Local IDs from accepted batches
remain available for later submissions in the same chunk; merely declaring an
unused entity does not register it. The Observer prompt includes illustrative
property, relationship and procedure payloads. Every submission includes both
arrays, uses a nonempty snake_case predicate, and cites an exact passage ID.
A new endpoint must be declared in the same batch unless its ID has already
been accepted or returned by lookup in this chunk. A relationship uses
`target`, not `value`; property/procedure claims use scalar `value`.
Rejected submissions and mixed-batch receipts include a bounded reference
catalog (up to 12 known entity IDs and 12 source IDs, with omitted counts).
The catalog is guidance, not an exhaustive allowlist; no source may be
substituted without supporting the claim. Text-validation errors identify the
field, applicable length limit, and offending value type or length. Repairs
do not relax provenance checks, change the correction budget, or alter the
toolkit during extraction.
An undeclared reference can resolve
by exact canonical name only when unambiguous within the known catalog.
Duplicate claims are tracked by typed canonical endpoints, value, predicate
and exact provenance, independent of model-local IDs or confidence changes.
After three rounds without new assertions, or the hard round/correction cap,
the backend may seal the validated subset (only when there is at least one
accepted assertion). A fresh extraction-only recovery is attempted once if
the budget ends with no valid knowledge. If that also fails, the chat stays
pending; unknown/malformed tool errors still fail safely. The tool schema
does not change within a chunk. Automatic bounded completion is logged
and persisted in finalized_chat.status=partial; ordinary completion is
complete. The existing SQLite checkpoint table is upgraded in place, and
previous finalized hashes remain intact. Partial checkpoints are skipped by
normal incremental migration, not automatically re-extracted. An append
preserves previous partial status; a full changed-prefix rewrite can clear it.
This flag denotes bounded extraction, not semantic verification or guaranteed
coverage of all possible facts. Source-backed aliases are searchable; ambiguous matches
remain separate. One batch can contain up to 40 entities and 80 assertions.
A small chat is typically one extraction chunk; long chats are partitioned
into bounded excerpts, each with at most twelve rounds and two correction
opportunities (a single five-round fresh recovery attempt is available when
no valid claim was produced). Trivial chats skip extraction. If native tool calling is not
available, an exact JSON batch is accepted only after identical validation.
No arbitrary commands, direct database writes or unrestricted graph tools.
All accepted graph proposals for a chat are committed atomically after each
chunk has a valid outcome (including explicitly recorded bounded subsets);
a wholly failed chunk preserves pending finalization. Chat title and profile phases
checkpoint independently so graph retries do not repeat completed phases.

Incremental finalization extracts only appended turns if the recorded content
hash prefix still matches; changed/deleted turns trigger replacement of that
chat's graph source records. Identical source support is idempotent. Explicit
user-sourced correction proposals supersede older property assertions
non-destructively at retrieval time; assistant claims cannot replace them;
ambiguous alternatives remain visible. Graph deletion/pruning removes the
chat's evidence and aliases, retains other-source evidence, and cleans orphaned
assertions/entities. Startup removes graph sources absent from the canonical
archive. Previously finalized archived chats are not automatically backfilled;
the next actual finalization of such a chat can populate its graph.

The **Browse knowledge graph** button in Run settings opens a dedicated,
resizable read-only knowledge browser through trusted Electron main-frame
IPC. It loads the first 30 entities without a query, shows graph totals,
supports name/alias/property search, type filtering, pagination and refresh,
and displays active/historical assertions with collapsible source quotes.
Relationship endpoints navigate to the corresponding entities by canonical ID.
A detail response is bounded to 80 assertions and four source records each.
It is a graph directory, not a graphical node editor; deletion continues
through existing chat deletion.

## Shutdown-only Observer maintenance

Normal chat finalization continues to extract source-backed knowledge,
including when defer Observer is disabled. **Redundancy review is a distinct
pipeline, not a fourth per-chat extraction operation.** Electron's existing
normal quit request runs: persist active chat → finalize pending chats →
prune → review pending graph redundancy → close the inference router.
Startup recovers ordinary chat finalization only. Terminal termination/SIGKILL
cannot execute a reliable finalizer; the queue is made durable before this
can happen, rather than relying on a signal handler.

### Detection, decisions and durable work

There is one shared graph, not separate graph databases per conversation.
The backend fingerprints raw entities, aliases, connected assertions and
source evidence; claim fingerprints include their source supports.
`maintenance_record.notProcessed` stores unscanned changed records in the
same SQLite transaction as graph writes/deletions. On quit, the current
profile values are fingerprinted too. Existing databases receive these
tables and views automatically; no Chroma or SQLite rebuild is required.

The deterministic candidate selector compares compatible entity types and
same-subject claims using lexical names/aliases, local graph context and
cached semantic embeddings. It reuses Chroma's ONNX MiniLM-L6-v2 CPU
embedding model (one instance per maintenance pass), not a new LLM,
Ettin reranking or a GPU inference-router slot. At most 256 new/changed
embedding inputs are processed per quit, batched by 32; cached vectors
are retained in SQLite. Lexical detection remains available if embeddings
fail, and unembedded records remain eligible for later passes.
Candidate selection keeps up to three neighboring proposals per record;
similarity thresholds are provisional (entity lexical 0.85/cosine 0.84,
claim lexical 0.88/cosine 0.86, profile lexical 0.90/cosine 0.86).
Profile overlap considers user-supported properties only; assertions are
subject/kind-compatible, and properties must retain the same predicate
to avoid changing correction semantics. Numeric conflicts and different
correction values are not eligible for equivalence.

Each candidate pair has a stable ID, endpoint content versions, score,
state, reason and last-review time in `maintenance_review`.
The status view exposes `notProcessed` (pending=true, distinct/equivalent=false).
Previously reviewed identical pairs are not sent back to the Observer.
Changed endpoints reopen only the affected pair; deleted endpoints remove
orphaned proposals. A profile-value change invalidates its suppression
immediately and reopens its review at the next shutdown scan.
Unchanged completed scans skip further candidate work; an unfinished
embedding/review backlog is resumed on subsequent normal quits.

The Observer receives bounded pairs with names, types, claims and actual
source excerpts through the separate, static `resolve_redundancy` toolkit.
It decides `equivalent` or `distinct` and records a reason. Uncertainty
must be distinct, not an automatic merge. The backend validates offered IDs,
versions, argument shape, type and numeric/correction constraints; fabricated
or stale decisions do not execute. A shutdown reviews at most 24 proposals
in four-pair requests (six requests, with no unbounded repair loop).
Completed decisions commit transactionally, failed/omitted decisions stay
pending and rotate behind other outstanding proposals. Newly exposed claim
candidates after entity consolidation may be queued for the next shutdown.
If shutdown fails or is killed before scanning, dirty records are durable;
if killed during scanning/review, SQLite rolls back incomplete transactions.
Completed decisions survive. A forced app termination does not start
Observer maintenance at next startup; the next normal quit tries again.

### Source-preserving restructuring

The backend builds a canonical graph projection using reviewed entity
equivalences and assertion equivalences, with a deterministic canonical
representative and alias navigation from old names/IDs. Exact equivalent
claims after entity normalization collapse automatically. Distinct reviews
block transitive merging; contradictory decisions reopen the blocked pair.
The projection is rebuilt atomically as decisions or sources change.
Raw entities, claims, aliases, supporting quotes, correction timestamps,
and the original archived turns remain intact. Invalidation restores
separate visible records while a changed pair waits for review. Existing
provenance deletion/cleanup continues to work. The model cannot issue
arbitrary deletion, mutate Chroma, rewrite a notebook, or fabricate evidence.

The graph browser displays canonical and raw entity/assertion counts plus
pending review and scan counts. Terminal diagnostics include
`[GRAPH MAINTENANCE]` discovery, accepted decision IDs, queue counts and
`notProcessed`; raw private prompt/evidence is not printed by the new logs.
The full decision audit is retained in SQLite. Stage/agent routing, main
tool schemas, existing RAG gates and CPU Ettin are unchanged. The graph
browser and Observer retain their original single-neighborhood inspection API;
prompt recall and explicit memory recall now use adaptive traversal.

Current scaling limits: fingerprints and within-type/subject candidate
comparisons scan the SQLite graph; the embeddings and Observer review
budgets are bounded but extremely large graphs will eventually benefit
from incremental nearest-neighbor indexing and more selective snapshots.
This design prioritizes recoverability and preservation of evidence;
actual semantic thresholds and shutdown duration need workstation validation.

## Verification

Run:
```bash
python -m unittest discover -s tests -p 'test_layered_memory.py' -v
python -m unittest discover -s tests -p 'test_chat_finalization.py' -v
python -m unittest discover -s tests -p 'test_graph_maintenance.py' -v
python -m unittest discover -s tests -p 'test_graph_traversal.py' -v
```

Tests use temporary SQLite files, scripted Observer responses, CPU reranker
doubles and a barrier that requires the load and recall workers to overlap.
They cover deduplication, corrections, source deletion, incremental and edited
chats, invalid sources, atomic retry, no-extraction chats, retrieval routing,
negative reranking, fallback, model residency and cancellation. The existing
engine tests exercise CPU reranking without switching GPU residency when
their dependencies are available. Maintenance tests cover restart durability, no-op and changed fingerprints,
equivalence projection/provenance, constraint conflicts, embedding backlog,
invalid/stale decisions, profile overlap and adaptive packing. Live
Observer semantic decisions and shutdown duration remain unverified in the
patch-build environment. The user has already verified Ettin CPU retrieval
on the workstation (~2.5 seconds for the full initial RAG pipeline).

On the workstation, enable Extended RAG (Memory retrieval tool may stay off), send a memory-related prompt while
a large assistant is cold, compare loader and [CPU MEMORY] logs, and confirm
the first generation starts after both tasks finish. Finalize a chat, inspect
the entity and its source; repeat with deferred mode, a correction, and chat
deletion. Test explicit memory_call while the large model stays loaded.

## Related configuration and modules

See [Configuration](Configuration.md) for the source-owned retrieval, candidate, graph-maintenance and traversal limits. [Application Runtime](Application_Runtime.md) describes startup recovery, chat checkpoints and shutdown ordering. The [module index](Module_Index.md#memory--layered-memory) maps each memory source file to its responsibility.
