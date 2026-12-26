# Layered memory and Observer knowledge graph

The previous Chroma chat archive, turn collection, FTS5 index, RRF fusion,
profile cache, notebook, current-chat search, rolling compaction and task harness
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
| Working | Existing live turns, current-chat FTS, compaction and active task state |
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
query excerpt rather than disabling RAG. Memory injection is bounded by
separate token budgets (semantic 1800, procedure 900, episodic 3000 maximum;
explicit caller total max 10000). Archived source IDs and role labels are
retained. Assistant-sourced assertions are reports, not verified results.
Graph/property retrieval uses bounded lexical matching and one-hop expansion,
not neural entity linking or arbitrary graph traversal.

The Extended RAG setting controls **automatic** prompt-time graph and
historical recall independently of the Memory retrieval tool setting.
The Memory retrieval tool setting grants explicit `memory_call` access;
otherwise the assistant must obtain current-turn approval. Turning Extended
RAG off does not revoke an explicit grant. Personal memory, current chat
and notebook remain available under existing rules. No Observer calls are
made on this recall path.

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
remain available for later submissions. An undeclared reference can resolve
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

## Verification

Run:
```bash
python -m unittest discover -s tests -p 'test_layered_memory.py' -v
python -m unittest discover -s tests -p 'test_chat_finalization.py' -v
```

Tests use temporary SQLite files, scripted Observer responses, CPU reranker
doubles and a barrier that requires the load and recall workers to overlap.
They cover deduplication, corrections, source deletion, incremental and edited
chats, invalid sources, atomic retry, no-extraction chats, retrieval routing,
negative reranking, fallback, model residency and cancellation. The existing
engine tests exercise CPU reranking without switching GPU residency when
their dependencies are available. Live Strata/llama/Basalt inference and real
Ettin CPU latency remain unverified in the patch-build environment.

On the workstation, enable Extended RAG (Memory retrieval tool may stay off), send a memory-related prompt while
a large assistant is cold, compare loader and [CPU MEMORY] logs, and confirm
the first generation starts after both tasks finish. Finalize a chat, inspect
the entity and its source; repeat with deferred mode, a correction, and chat
deletion. Test explicit memory_call while the large model stays loaded.
