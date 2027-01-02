# Layered memory and retrieval (RAG)

This guide covers the runtime memory controller, ordinary conversation storage,
personal memory, episodic retrieval, CPU reranking and context packing. The
[Knowledge Graph](Knowledge_Graph.md) guide separately describes the structured
entity/assertion ecosystem, its Observer-driven extraction, source lifecycle,
redundancy review and adaptive traversal. Both are components of the memory
module and contribute evidence to the same assistant prompt.

## Architecture and responsibilities

The architecture separates durable memory from the retrieval policy: storing
something is not a decision to include it in every future prompt. The backend
selects the relevant layers and packs a bounded set of evidence on demand.
The historical chat archive remains authoritative; indexes and graph records
are derived from it, and neither replaces the full conversation.

```mermaid
flowchart TD
    A[Incoming user turn] --> B[Automatic RAG toggle and memory gate]
    B --> C[Adaptive memory controller]
    C --> D[Personal profile / notebook]
    C --> E[Graph evidence when selected]
    C --> F[Episodic retrieval when selected]
    F --> G[Chroma vector search]
    F --> H[FTS5 BM25 search]
    G --> I[Weighted RRF]
    H --> I
    I --> J[CPU Ettin reranker]
    E --> K[Deduplication and adaptive packing]
    J --> K
    D --> L[Prompt assembly]
    K --> L
    M[Current raw working window] --> L
    L --> N[Main assistant inference]
```

The diagram shows potential sources, not a mandatory sequence of searches. The personal/profile branch is independent of the automatic RAG toggle.
Profile/notebook and working context are maintained independently of the
additional automatic recall budget; a direct route does not require either
historical search or graph traversal. Explicit recall enters the same
controller through a tool call after permission validation.

| Component | Responsibility |
|---|---|
| `MemoryManager` (`memory_manager.py`) | Persistent source archive and derived indexes, profile/notebook access, graph ownership |
| `RAGGate` (`rag_gates.py`) | Basic memory intent and conversational signals |
| `MemoryRetrievalController` (`layered_retrieval.py`) | Route selection, graph/history fallback, reranking and packing |
| `working_memory.py` | Bounded current-chat raw context |
| `preparation.py` | Concurrent memory preparation and main model acquisition |
| `chat_finalization.py` | Pending chat finalization and independently checkpointed phases |
| `BackgroundModelManager` / `ettin_reranker.py` | Lazy CPU cross-encoder loading, reuse and inference |

## Persistence, source ownership and indexing

By default, memory is stored under `assistant/memory_db/`. The Chroma
persistent client opens five collections; the graph and lexical index use
separate SQLite stores in the same directory.

| Store | Meaning |
|---|---|
| Chroma `chat_history` | Canonical whole-conversation archive and UI history |
| Chroma `memory_turns` | Turn-level vector-search index derived from archived conversations |
| `memory_turns_fts.sqlite3` / `memory_turns_fts` | FTS5 lexical index over those turn records |
| Chroma `user_profile` | Durable selected personal facts, exposed through a profile cache |
| Chroma `assistant_notebook` | Separately maintained notebook, not an inferred graph |
| Chroma `rag_intent_anchors` | Intent reference collection maintained incrementally |
| `knowledge_graph.sqlite3` | Source-backed structured knowledge; see [Knowledge Graph](Knowledge_Graph.md#graph-storage-and-finalization) |

`MemoryManager.sync_turn_index` splits a saved conversation into searchable
turns, assigns stable IDs using chat identity, position and content, and
populates the vector and FTS indexes with source metadata. It parses before
removing old index records; an unparseable document does not erase a usable
index. `_ensure_turn_index` reconciles the derived indexes with the archive
on startup. Changes and deletions are propagated to derived state; the full
conversation remains the source of truth. Chroma and SQLite are not a single
distributed atomic transaction, so index reconciliation matters after an
interrupted write. Back up the complete directory while the app is stopped,
not individual collections in isolation.

Working memory is not a second permanent archive. It is a bounded live view
of the current conversation; the historical turn index is optimized for
recall rather than for reconstructing the current chat. The profile is also
not a graph substitute: its selected fields (such as education, career goal
and preferences) provide compact personal context without requiring a fresh
search. Observer finalization updates that profile independently from the
structured graph phase. Notebook contents remain separately managed.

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
The main loop uses a stable tool catalog for the logical turn; changes to admission and adaptive policy do not rewrite already submitted messages.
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
One workstation trace reported 2.334 seconds for 24 candidates (2.536 seconds for total retrieval), but this is an observed example rather than a latency guarantee. Re-evaluate local latency, accuracy and raw score cutoff after hardware/model changes.

## Layered retrieval

| Layer | Stored data and retrieval |
|---|---|
| Working | Recent raw turns, archived canonical turns, current-chat FTS and active task state |
| Personal | Existing profile cache and notebook |
| Episodic | Existing Chroma/FTS5 turns and weighted RRF |
| Semantic | Source-backed SQLite entity/property/relation records |
| Procedural | Graph procedure assertions describing reported reusable solutions |

The deterministic `MemoryRetrievalController` routes direct/social,
current-context, personal/structured, layered and deep/explicit recall.
Exact personal fact recall can skip neural reranking. When episodic retrieval
is needed, the existing hybrid candidate generator runs, with at most 24
candidates passed to CPU Ettin. Explicit `memory_call` uses this same
controller instead of switching to Observer. Long prompts use a bounded
query excerpt rather than disabling RAG. Memory injection uses an adaptive route-specific combined budget (see below);
explicit caller total remains capped at 24,000 approximate tokens. Archived source IDs and role labels are
retained. Assistant-sourced assertions are reports, not verified results.
Graph/property retrieval uses the [adaptive graph traversal controller](Knowledge_Graph.md#adaptive-graph-traversal). It expands canonical, source-backed relationships within route-specific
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

Automatic layered RAG retains its adaptive limits and CPU Ettin reranker. Explorers retain their smaller internal recall cap for the 64K slot. Observer still handles final chat titles, profile facts, graph extraction and scheduled graph maintenance (including the existing defer setting). Direct web evidence packing is a separate extractive CPU policy, not an Observer call. See [Tools](Tools.md) and [Resource Monitor](Resource_Monitor.md).

## Episodic search: candidate generation, fusion and reranking

Episodic recall retrieves *what was said* in archived turns, not only an
Observer's interpretation. This makes it valuable for code, logs, exact
identifiers and history that was never expressed as graph assertions.
`get_memory_candidates_detailed` uses `_hybrid_candidates` then restores
source metadata for the fused records.

1. **Vector search:** Chroma returns semantically nearby turn documents. This
   can match related wording even when an exact term is absent.
2. **Lexical search:** `_lexical_query` builds a bounded quoted OR expression
   (up to 24 eligible terms), and `_lexical_candidates` uses SQLite FTS5
   `bm25()` ordering. This helps with names, filenames and model versions.
3. **Weighted reciprocal rank fusion (RRF):** results are joined by turn ID,
   not by text. The two rankings are combined without pretending that a
   Chroma distance and a BM25 score use the same numeric scale.
4. **Cross-encoder reranking:** the highest fused candidates are scored as
   query/document pairs by CPU Ettin. Long documents can be represented by
   excerpts for scoring; the selected evidence still comes from the source
   candidate, subject to independent packing limits.
5. **Selection:** scores below the raw relevance cutoff are excluded;
   selected records are deduplicated and allocated an evidence token budget.

The implemented fusion formula for a turn `t` is:

```text
RRF(t) = 1.00 / (60 + vector_rank(t))
       + 1.15 / (60 + lexical_rank(t))
```

Ranks start at one; a missing ranking contributes zero. For example, a turn
ranked second by vector search and fourth lexically scores approximately
0.0341, while a vector-only first-place match scores about 0.0164. The lexical
weight deliberately favors exact technical matches slightly; it does not
prove relevance. Current-chat records are excluded from historical recall
when the caller supplies the live chat ID.

| Limit | Default |
|---|---:|
| Generic vector / lexical candidate limits | 30 / 30 |
| Generic fusion limit | 40 |
| Episodic fusion limit | 30 |
| Maximum pairs sent to Ettin | 24 |
| Reranked result target | 8 |
| RRF fallback on reranker failure | at most 3 |

The episodic path calculates its vector/lexical breadth from the conversation
and turn limits with a floor of 20; the later rerank and packing caps remain
independent. Candidate breadth, reranker score threshold and packed token
budget solve different problems. Raising `max_memory_tokens` does not
automatically increase the search breadth or make a poor match relevant.
A successful rerank with no relevant result is intentionally different from
an unavailable reranker; only the latter uses the bounded fallback.

### How the router chooses evidence

`MemoryRetrievalController.retrieve` evaluates basic intent, looks up known
entity names/aliases (except trivial conversational cases), then selects a
route. `GraphTraversal.run` serves selected structured reads first; episodic
search runs when the route calls for history, or when requested memory
recall finds no graph evidence. A direct or working route avoids heavy
historical retrieval. `automatic` and `explicit` use the retrieved records
with different packing policies. Illustrative queries:

| User request | Likely route and reason |
|---|---|
| "What is RRF?" | Usually direct; asking about a retrieval algorithm is not itself asking for personal history. |
| "What hardware do I use?" | Personal/structured; prefer known profile and sourced properties, with historical fallback if needed. |
| "What did we change in the retrieval module last month?" | Historical/layered; preserve archived chronology alongside structured evidence. |
| "How did we previously fix the worker context overflow?" | Procedural/layered; seek reusable procedures and their original discussion. |
| Explicit `memory_call` | Deep recall, requesting graph and episodic evidence; bounded by the caller's cap. |

These are examples, not deterministic outcomes for every wording or database.
Graph traversal ranking and episodic RRF/Ettin scoring are separate systems;
packing combines the resulting records, not their incomparable raw scores.

## Adaptive memory injection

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
records. Explicit recall respects the caller's 500–24,000 estimated-token ceiling (legacy default 4,000).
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

## Routing diagnostics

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

## Verification and tuning

```bash
python -m unittest discover -s tests -p 'test_layered_memory.py' -v
python -m unittest discover -s tests -p 'test_raw_working_memory.py' -v
python -m unittest discover -s tests -p 'test_chat_finalization.py' -v
```

The tests use temporary stores, scripted responses and CPU reranker doubles.
They exercise routing, negative reranking, bounded fallback, deduplication,
packing, raw-window preservation, finalization and cancellation. The loader/
recall barrier verifies their overlap. See the graph guide for the additional
extraction, provenance, maintenance and traversal tests.

On the workstation, compare a cold and a warm memory-related request with
Extended RAG enabled (the explicit Memory tool may remain disabled). Compare
`[RAG AUTO]`, `[RAG RRF]`, `[RAG RERANK]`, `[RAG PACK]` and loader timings.
Confirm the first generation starts after retrieval and loading finish.
Then disable automatic recall and test explicit `memory_call` with approval
while the same main model remains loaded. Verify returned records against
the original conversation, not merely the model's final answer. A larger
retrieved context can increase prefill cost even when retrieval is fast.
The observed ~2.5-second cold-overlapped RAG run on one workstation is not
a universal latency guarantee.

## Related configuration and modules

See [Configuration](Configuration.md) for candidate, score and layer limits,
[Application Runtime](Application_Runtime.md) for checkpoints and lifecycle,
[Knowledge Graph](Knowledge_Graph.md) for structured memory, and the
[module index](Module_Index.md#memory--layered-memory) for source ownership.

## Relationship to task knowledge and semantic acceptance

The working/episodic/semantic/procedural memory layers are distinct from the
bounded previous-task observation cache. The latter stores recent repository
discoveries, commands, stage reports and final known-file fingerprints for
the same chat and workspace, not permanent personal or knowledge-graph
assertions. Use `inspect_previous_task_cache` for implementation follow-ups;
use historical memory tools for conversation recall. Cached file identities
must be rechecked before relying on them. See [Resource Monitor](Resource_Monitor.md).

Final task semantic acceptance uses the dedicated LFM3 CPU explorer service,
not Ettin, the Observer, or a separate knowledge-graph maintenance model.
It evaluates only bounded task evidence after stage execution, does not
modify persistent memory, and cannot promote failed deterministic checks.
Observer remains responsible for chat finalization and graph extraction,
including reference-aware submission repairs and shutdown-only maintenance.
See [Semantic Review](Semantic_Review.md).
