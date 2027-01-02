# Knowledge graph and entity memory

The knowledge graph is the persistent semantic and procedural subsystem of
Personal-Assistant's memory architecture. Whereas [layered memory and RAG](Layered_Memory.md)
retrieve archived turns and assemble a bounded prompt, this subsystem builds
and maintains a source-backed representation of entities, their properties,
relationships and reported procedures. It models knowledge *across* chats;
there is one shared graph, not one database per conversation. Each source
remains attributable to its originating chat, turn and role.

## Architecture and ownership

There are three independent execution paths. The Observer proposes structured
knowledge during chat finalization, the backend validates and stores it;
shutdown maintenance resolves potential redundancy; query-time traversal
reads the resulting canonical graph without launching Observer. These paths
have separate budgets and lifecycles.

```mermaid
flowchart TD
    A[Canonical archived turns] --> B[Chat finalization]
    B --> C[Observer extraction tools]
    C --> D[Backend validation and atomic commit]
    D --> E[Raw entities / assertions / supports]
    E --> F[Durable dirty-record queue]
    F --> G[Shutdown candidate discovery]
    G --> H[Observer redundancy decisions]
    H --> I[Backend canonical projection]
    E --> I
    I --> J[Adaptive graph traversal]
    K[Memory route and query] --> J
    J --> L[Ranked source-backed records]
    L --> M[Layered memory packing]
    I --> N[Read-only knowledge browser]
```

| Component | Responsibility |
|---|---|
| `memory_manager.py` | Owns graph instance; coordinates archive deletion/reconciliation and query embedding |
| `chat_finalization.py` | Durable title/profile/graph phases, recovery and maintenance preparation |
| `observer_graph.py` | Extraction prompts, source IDs, bounded tool loop, staged batch validation/repair |
| `knowledge_graph.py` | Transactional entity/assertion/support storage and query APIs |
| `graph_maintenance.py` | Fingerprints, candidate selection, embeddings, review queue, canonical projection |
| `graph_traversal.py` | Adaptive read-only seed selection, ranking, path traversal and evidence results |
| `layered_retrieval.py` | Requests graph evidence and combines it with other selected memory layers |
| Electron `memory-graph.js` | Read-only user inspection and navigation |

## Knowledge representation

An **entity** identifies a person, project, software, hardware, organization,
concept, place, event, workflow, preference or other named subject. An
**assertion** states something about it. A **support** connects an assertion
to the exact text from which it was extracted. These are independent records:
one assertion may have multiple supports, and one entity may have many
assertions. The graph is relational SQLite storage with graph semantics,
not a separate graph database server or a vector database replacing Chroma.

| Assertion kind | Representation | Illustrative claim |
|---|---|---|
| Property | Subject, predicate, scalar value | Project Atlas has version 1.0 |
| Relationship | Subject, predicate, target entity | Project Atlas uses SQLite |
| Procedure | Subject, predicate, scalar procedure value | Project Atlas can be tested with `pytest` |

A relationship is a directed graph edge; a property or procedure is terminal
information attached to the subject, not another traversable entity. Traversal
can follow relationship edges in either direction while preserving their
original stored subject/predicate/target. For example:

```mermaid
flowchart LR
    A[Project Atlas] -->|uses| B[SQLite]
    A -->|version| C[1.0]
    A -->|test procedure| D[Run pytest]
    B -->|implementation_language| E[C]
```

The diagram is illustrative, not a dump of persisted user data. `version`,
`test procedure` and `implementation_language` illustrate terminal values
(the literal `C` here is a value, not an entity). Only `uses` links two
entities in this example.

### Provenance and identity

A stored quote establishes provenance, not independent truth. A user might
correct a previously stated value; an assistant might have described an
unverified result. Role, timestamps, confidence and correction information
remain attached to supports. The extraction model cannot invent source IDs,
turns or quotes; semantic entailment is still not guaranteed by substring
validation alone. This is why the raw archive remains accessible.

## Graph storage and finalization

`assistant/memory_db/knowledge_graph.sqlite3` is a separate transactional
store; no Chroma migration or eager historical reprocessing. Tables represent
raw entities, source-backed aliases, typed assertions, supporting
conversation/turn/role/quote records, and finalized turn-hash prefixes.
Entity resolution uses normalized name + type; aliases can be looked up
and Observer is instructed to reuse canonical names. No fuzzy entity merge.
Relationships are represented by assertion target IDs. Properties and procedure
descriptions are scalar values. Every accepted assertion requires a real
verbatim source quote in the specified archived turn and role; confidence is
an Observer-proposed heuristic, not a verified probability.

### Raw SQLite schema

| Table | Purpose |
|---|---|
| `entity` | Stable hashed ID, display name, normalized name and type; unique normalized name/type pair |
| `assertion` | Stable claim ID, subject, predicate, kind and either target ID or value |
| `support` | Exact claim/chat/turn/role/quote identity, observation time, replacement and confidence metadata |
| `entity_alias` | Source-associated alternative names, keyed by entity/name/chat |
| `finalized_chat` | Ordered turn hashes and extraction completion status |

Names normalize using Unicode NFKC, case folding and whitespace folding.
Stable graph keys use SHA-256 over structured serialized input, shortened to
32 hexadecimal characters; model-local IDs are only temporary extraction
references. Different types remain separate even with identical names.
Assertions store repeated support rather than creating a new fact for every
chat. `KnowledgeGraph.commit` validates again at the transactional boundary;
foreign keys and cleanup protect referential integrity. `pending` compares
recorded turn hashes to decide incremental append versus replacement.

### Observer submission contract

Suppose the current chunk exposes `s1` containing "Project Atlas uses SQLite."
and `s2` containing "Project Atlas is version 1.0." The following is an
illustrative `submit_knowledge` payload:

```json
{
  "entities": [
    {"id": "atlas", "name": "Project Atlas", "type": "project"},
    {"id": "sqlite", "name": "SQLite", "type": "software"}
  ],
  "assertions": [
    {"subject": "atlas", "predicate": "uses", "kind": "relationship",
     "target": "sqlite", "source_id": "s1"},
    {"subject": "atlas", "predicate": "version", "kind": "property",
     "value": "1.0", "source_id": "s2"}
  ]
}
```

Each assertion is validated against its own source. The backend translates
local references into canonical IDs and the passage ID into actual source
role/turn/quote. Once `atlas` has been accepted, later submissions in the
same chunk can use it with `entities: []` if no new endpoint is needed.
A declaration without an accepted assertion is not a registered entity.
Do not send `turn`, `role` or `quote` together with `source_id`. A procedure
uses `kind: "procedure"` and `value`, not a relationship target. A correction
requires `replace: true` and explicit user-originated property evidence.

### Extraction lifecycle and validation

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

### User inspection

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

### Raw versus canonical identity

The maintenance tables are separate from extraction tables:
`maintenance_record` tracks dirty content, `maintenance_scan` and
`maintenance_meta` track scan state, `maintenance_review` persists proposed
pairs and decisions, and `maintenance_embedding` caches versioned vectors.
`maintenance_entity_map` and `maintenance_assertion_map` map raw identities
to canonical representatives. The `graph_entity`, `graph_assertion`,
`graph_support` and `graph_alias` views expose the canonical read model.
`maintenance_review_status` exposes pending versus reviewed state.

For instance, two chats might independently introduce "Atlas" and "Project
Atlas" as project entities. Exact normalized identity is handled when
writing; these different normalized names initially remain distinct. A
shutdown scan may propose equivalence. Only an accepted Observer decision
plus backend checks creates the projection mapping. Both source histories
are retained, and old names lead to the representative. If a later edit
changes the evidence, affected versioned decisions can be invalidated and
separate identities reappear pending review. If the two names describe
unrelated projects, a `distinct` decision suppresses repeat review for the
same versions. This differs from physically deleting a node or overwriting
an archived chat.

The same mechanism can consolidate equivalent claim wording, and approved
profile/graph overlap can reduce redundant *prompt injection*. Neither
operation discards provenance. Conflicting values are not automatically
synonyms; user-sourced correction semantics remain deliberately separate
from redundancy decisions.

Current scaling limits: fingerprints and within-type/subject candidate
comparisons scan the SQLite graph; the embeddings and Observer review
budgets are bounded but extremely large graphs will eventually benefit
from incremental nearest-neighbor indexing and more selective snapshots.
This design prioritizes recoverability and preservation of evidence;
actual semantic thresholds and shutdown duration need workstation validation.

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

### Traversal example and integration with RAG

If the query asks which database Project Atlas uses, matching `Project Atlas`
seeds the path at depth zero. A relevant `uses` relationship can reach SQLite
at depth one; a two-hop route could continue along an eligible relationship
from SQLite, but only if relevance and visit/fanout limits allow it. A
property directly on Atlas can be returned without visiting SQLite at all.
The maximum depth does not imply that arbitrary neighbors will be injected.
For a multi-hop result, the path is evidence of connectivity; every returned
assertion also has its own source evidence. It is not valid to treat the
path as a newly verified inference or as proof of a causal claim.

The adaptive memory router chooses whether to request graph reads. The graph
subsystem chooses seeds, expansions, ranking and stop conditions. The
[layered packing controller](Layered_Memory.md#adaptive-memory-injection)
then chooses which returned facts fit beside procedures and archived turns.
The graph score is not a BM25, RRF or Ettin score; the two retrieval paths
are complementary and their raw ranks are not combined into a common
confidence probability. Exact duplicate source coverage can remove redundant
episodes from the prompt without removing their source storage.

## Verification, operations and limitations

```bash
python -m unittest discover -s tests -p 'test_layered_memory.py' -v
python -m unittest discover -s tests -p 'test_observer_submission_feedback.py' -v
python -m unittest discover -s tests -p 'test_chat_finalization.py' -v
python -m unittest discover -s tests -p 'test_graph_maintenance.py' -v
python -m unittest discover -s tests -p 'test_graph_traversal.py' -v
```

These regression suites cover source validation, incremental extraction,
corrections, pruning, atomic retry, bounded extraction, stale decisions,
projection provenance, pending queue recovery, embedding backlog, traversal
bounds and relevance/packing integration. They use temporary SQLite databases
and scripted Observer responses; they do not establish real-model semantic
accuracy. Live Observer output quality and shutdown duration depend on the
chosen model, data and hardware.

For a live check, finalize a conversation containing a clearly named project
and exact facts, inspect its source records, append a user correction, and
confirm historical versus active assertions. Repeat with deferred Observer,
then close the app normally and inspect maintenance queue counts. Delete a
source chat and verify that other-source assertions remain. Test both exact
name and multi-hop recall, comparing `[GRAPH TRAVERSAL]` and `[RAG PACK]`
diagnostics. Back up the entire memory directory first when testing deletion.

The current system does not guarantee complete extraction of every possible
fact, exhaustive entity resolution, meaning-level proof of every claim, or
unbounded semantic graph search. Previously finalized chats remain untouched
until explicitly reprocessed or finalized again. Graph extraction and
maintenance can lag the archive, and a failed review may remain pending.
Do not conflate the graph with task DAGs, the previous-task cache, or the
[semantic task review](Semantic_Review.md): those have separate lifecycles
and do not author persistent knowledge graph assertions.

See [Configuration](Configuration.md) for graph controls,
[Application Runtime](Application_Runtime.md) for shutdown and recovery,
[Frontend](Frontend.md) for the browser, and [Layered Memory](Layered_Memory.md)
for RAG routing, episodic fusion, reranking and prompt packing.
