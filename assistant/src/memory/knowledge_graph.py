"""Source-backed, bounded SQLite knowledge graph. No model or router dependency."""
import hashlib
import json
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from memory import graph_maintenance

# Module policy and limits (preserve defaults unless intentionally tuning).
DEFAULT_TEXT_CHARS = 300
MAX_ENTITY_ALIASES = 5
MIN_ALIAS_CHARS = 3
SQLITE_TIMEOUT_SECONDS = 15
DEFAULT_LOOKUP_LIMIT = 8
MIN_LOOKUP_TERM_CHARS = 3
MAX_LOOKUP_TERMS = 16
DEFAULT_BROWSE_LIMIT = 30
MAX_BROWSE_QUERY_CHARS = 500
MAX_BROWSE_LIMIT = 60
ENTITY_DETAIL_ASSERTIONS = 80
MAX_ASSERTION_SOURCES = 4
MAX_RELATED_TERMS = 12
MIN_RELATED_ENTITIES = 6
DEFAULT_INSPECT_LIMIT = 30
DEFAULT_SEARCH_LIMIT = 20
MAX_INSPECT_ENTITIES = 12
MAX_INSPECT_SUPPORT_ROWS = 500
MAX_DETAIL_ALIAS_ROWS = 50
SEARCH_SEED_LIMIT = 6
MAX_RELATED_SEARCH_ROWS = 6

MAX_ENTITIES = 40
MAX_ASSERTIONS = 80
TYPES = {"person", "organization", "project", "software", "hardware", "concept",
         "place", "event", "workflow", "preference", "other"}


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def key(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:32]


def text(value, size=DEFAULT_TEXT_CHARS, *, field=None):
    if not isinstance(value, str) or not value.strip() or len(value) > size:
        if field:
            actual = f"{len(value)} characters" if isinstance(value, str) else type(value).__name__
            raise ValueError(f"{field}: expected nonempty text of at most {size} characters; got {actual}")
        raise ValueError("Expected nonempty bounded text")
    return value.strip()


def turn_hashes(turns):
    return [[t["index"], key(t["turn"])] for t in turns]


def evidence_map(turns):
    out = {}
    for turn in turns:
        for msg in turn["turn"]:
            if msg.get("role") in {"user", "assistant"} and isinstance(msg.get("content"), str):
                out.setdefault((turn["index"], msg["role"]), []).append(msg["content"])
    return out


def validate_batch(batch, turns):
    """Require verbatim source text, existing local references, and finite data."""
    if not isinstance(batch, dict) or set(batch) != {"entities", "assertions"}:
        raise ValueError("Provide entities and assertions")
    entities, assertions = batch["entities"], batch["assertions"]
    if not isinstance(entities, list) or not isinstance(assertions, list):
        raise ValueError("Expected lists")
    if len(entities) > MAX_ENTITIES or len(assertions) > MAX_ASSERTIONS:
        raise ValueError("Knowledge batch too large")
    ids = set()
    for entity in entities:
        if not isinstance(entity, dict) or set(entity) - {"id", "name", "type", "aliases"}:
            raise ValueError("Invalid entity fields")
        ident = text(entity.get("id"), 64, field="entity.id")
        text(entity.get("name"), field="entity.name")
        if ident in ids or entity.get("type") not in TYPES:
            raise ValueError("Duplicate entity ID or unsupported type")
        aliases = entity.get("aliases", [])
        if not isinstance(aliases, list) or len(aliases) > MAX_ENTITY_ALIASES:
            raise ValueError("Expected at most five aliases")
        for alias in aliases:
            text(alias, 150, field="entity.alias")
            if len(normalize(alias)) < MIN_ALIAS_CHARS:
                raise ValueError("Alias too short")
        ids.add(ident)
    available = evidence_map(turns)
    used = set()
    for a in assertions:
        if not isinstance(a, dict) or set(a) - {"subject", "predicate", "target", "value", "kind",
                "turn", "role", "quote", "replace", "confidence"}:
            raise ValueError("Invalid assertion fields")
        subject = text(a.get("subject"), 64, field="assertion.subject")
        predicate = text(a.get("predicate"), 100, field="assertion.predicate")
        if subject not in ids or not re.fullmatch(r"[a-z][a-z0-9_]*", predicate):
            raise ValueError("Unknown subject or invalid predicate (snake_case required)")
        used.add(subject)
        kind = a.get("kind")
        if kind not in {"property", "relationship", "procedure"}:
            raise ValueError("Invalid assertion kind")
        if kind == "relationship":
            target = text(a.get("target"), 64, field="assertion.target")
            if target not in ids or "value" in a or a.get("replace"):
                raise ValueError("Relationship needs known target; cannot overwrite relationships")
            used.add(target)
        else:
            value = a.get("value")
            if "target" in a or not isinstance(value, (str, int, float, bool)) or value is None:
                raise ValueError("Property/procedure needs scalar value")
            if isinstance(value, str):
                text(value, 2000 if kind == "procedure" else 500, field="assertion.value")
            json.dumps(value, allow_nan=False)
        turn, role = a.get("turn"), a.get("role")
        quote = text(a.get("quote"), 500, field="assertion.source_quote")
        if type(turn) is not int or role not in {"user", "assistant"} or not any(
                quote in source for source in available.get((turn, role), [])):
            raise ValueError("Source quote does not occur in the cited turn/role")
        if "confidence" in a and (type(a["confidence"]) not in (int, float) or not 0 <= a["confidence"] <= 1):
            raise ValueError("confidence must be between 0 and 1")
        if "replace" in a and type(a["replace"]) is not bool:
            raise ValueError("replace must be boolean")
        if a.get("replace") and (kind != "property" or role != "user"):
            raise ValueError("Only explicitly sourced user property corrections may replace a value")
    if ids != used:
        raise ValueError("Every entity must have source-backed assertions")
    for e in entities:
        for alias in e.get("aliases", []):
            if not any(e["id"] in {a["subject"], a.get("target")} and
                       normalize(alias) in normalize(a["quote"]) for a in assertions):
                raise ValueError("Alias requires a supporting source quote")
    return batch


class KnowledgeGraph:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS entity(
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, normalized TEXT NOT NULL,
                    type TEXT NOT NULL, UNIQUE(normalized,type));
                CREATE TABLE IF NOT EXISTS assertion(
                    id TEXT PRIMARY KEY, subject TEXT NOT NULL REFERENCES entity(id),
                    predicate TEXT NOT NULL, kind TEXT NOT NULL,
                    target TEXT REFERENCES entity(id), value TEXT);
                CREATE TABLE IF NOT EXISTS support(
                    assertion_id TEXT NOT NULL REFERENCES assertion(id) ON DELETE CASCADE,
                    chat_id TEXT NOT NULL, turn INTEGER NOT NULL, role TEXT NOT NULL,
                    quote TEXT NOT NULL, observed_at TEXT NOT NULL, replaces INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    PRIMARY KEY(assertion_id,chat_id,turn,role,quote));
                CREATE INDEX IF NOT EXISTS support_chat ON support(chat_id);
                CREATE INDEX IF NOT EXISTS assertion_subject ON assertion(subject,predicate);
                CREATE INDEX IF NOT EXISTS assertion_target ON assertion(target);
                CREATE TABLE IF NOT EXISTS entity_alias(
                    entity_id TEXT NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
                    normalized TEXT NOT NULL, alias TEXT NOT NULL, chat_id TEXT NOT NULL,
                    PRIMARY KEY(entity_id,normalized,chat_id));
                CREATE INDEX IF NOT EXISTS alias_name ON entity_alias(normalized);
                CREATE TABLE IF NOT EXISTS finalized_chat(
                    chat_id TEXT PRIMARY KEY, hashes TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'complete');
            """)
            db.executescript(graph_maintenance.SCHEMA)
            if "status" not in {row[1] for row in db.execute("PRAGMA table_info(finalized_chat)")}:
                db.execute("ALTER TABLE finalized_chat ADD COLUMN status TEXT NOT NULL DEFAULT 'complete'")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=SQLITE_TIMEOUT_SECONDS)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def pending(self, chat_id, turns):
        hashes = turn_hashes(turns)
        with self.connect() as db:
            row = db.execute("SELECT hashes FROM finalized_chat WHERE chat_id=?", (chat_id,)).fetchone()
        prior = json.loads(row["hashes"]) if row else []
        prefix = hashes[:len(prior)] == prior
        return turns[len(prior):] if prefix else turns, not prefix, hashes

    @staticmethod
    def _cleanup(db):
        db.execute("DELETE FROM assertion WHERE NOT EXISTS (SELECT 1 FROM support WHERE assertion_id=assertion.id)")
        db.execute("""DELETE FROM entity WHERE NOT EXISTS (SELECT 1 FROM assertion
                     WHERE subject=entity.id OR target=entity.id)""")

    def commit(self, chat_id, turns, batches, observed_at, *, replace_chat=False, partial=False):
        # Validation is repeated at the commit boundary; extraction cannot
        # introduce assertion sources outside this exact conversation.
        for batch in batches:
            validate_batch(batch, turns)
        with self.connect() as db:
            if replace_chat:
                db.execute("DELETE FROM support WHERE chat_id=?", (chat_id,))
                db.execute("DELETE FROM entity_alias WHERE chat_id=?", (chat_id,))
            for batch in batches:
                mapping = {}
                for e in batch["entities"]:
                    norm = normalize(e["name"])
                    ident = key(e["type"], norm)
                    db.execute("INSERT OR IGNORE INTO entity VALUES (?,?,?,?)",
                               (ident, e["name"], norm, e["type"]))
                    mapping[e["id"]] = ident
                    for alias in e.get("aliases", []):
                        db.execute("INSERT OR IGNORE INTO entity_alias VALUES (?,?,?,?)",
                                   (ident, normalize(alias), alias, chat_id))
                for a in batch["assertions"]:
                    subject = mapping[a["subject"]]
                    target = mapping.get(a.get("target"))
                    value = json.dumps(a["value"], ensure_ascii=False, sort_keys=True) if "value" in a else None
                    ident = key(subject, a["predicate"], a["kind"], target, value)
                    db.execute("INSERT OR IGNORE INTO assertion VALUES (?,?,?,?,?,?)",
                               (ident, subject, a["predicate"], a["kind"], target, value))
                    db.execute("INSERT OR IGNORE INTO support VALUES (?,?,?,?,?,?,?,?)",
                               (ident, chat_id, a["turn"], a["role"], a["quote"], observed_at,
                                int(a.get("replace", False)), float(a.get("confidence", 0.7))))
            self._cleanup(db)
            # A later append cannot relabel a previously bounded extraction
            # as exhaustive; a full replacement can clear the old status.
            previous = db.execute("SELECT status FROM finalized_chat WHERE chat_id=?", (chat_id,)).fetchone()
            status = "partial" if partial or (not replace_chat and previous and previous["status"] == "partial") else "complete"
            db.execute("INSERT OR REPLACE INTO finalized_chat(chat_id,hashes,status) VALUES (?,?,?)",
                       (chat_id, json.dumps(turn_hashes(turns)), status))
            graph_maintenance.graph_changed(db)
            if partial:
                print(f"[OBSERVER GRAPH] chat {chat_id}: checkpointed partial validated extraction")

    def delete_chat(self, chat_id):
        with self.connect() as db:
            db.execute("DELETE FROM support WHERE chat_id=?", (chat_id,))
            db.execute("DELETE FROM entity_alias WHERE chat_id=?", (chat_id,))
            db.execute("DELETE FROM finalized_chat WHERE chat_id=?", (chat_id,))
            self._cleanup(db)
            graph_maintenance.graph_changed(db)

    def reconcile(self, chat_ids):
        with self.connect() as db:
            ids = {r[0] for r in db.execute("SELECT chat_id FROM finalized_chat")}
        for ident in ids - set(chat_ids):
            self.delete_chat(ident)

    def lookup(self, query, limit=DEFAULT_LOOKUP_LIMIT):
        q = normalize(query)
        tokens = [t for t in re.findall(r"[\w.+-]+", q) if len(t) >= MIN_LOOKUP_TERM_CHARS][:MAX_LOOKUP_TERMS]
        if not tokens:
            return []
        # Search bounded candidate pool by literal terms; Python verifies
        # exact name boundaries, rather than merging similar embeddings.
        conditions = " OR ".join("instr(normalized,?)>0" for _ in tokens)
        with self.connect() as db:
            rows = [dict(r) for r in db.execute(
                f"SELECT id,name,normalized,type FROM graph_entity WHERE {conditions} LIMIT 100", tokens)]
            aliases = [dict(r) for r in db.execute(f"""SELECT entity_id,normalized,alias
                FROM graph_alias WHERE {conditions} LIMIT 100""", tokens)]
            existing = {r["id"]: r for r in rows}
            for alias in aliases:
                if alias["entity_id"] not in existing:
                    row = db.execute("SELECT id,name,normalized,type FROM graph_entity WHERE id=?", (alias["entity_id"],)).fetchone()
                    if row:
                        existing[row["id"]] = dict(row)
                if alias["entity_id"] in existing:
                    existing[alias["entity_id"]].setdefault("aliases", []).append(alias["normalized"])
        for row in existing.values():
            names = [row["normalized"], *row.get("aliases", [])]
            row["score"] = max(10 if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", q) else sum(
                t in name.split() for t in tokens) for name in names)
        return sorted((r for r in existing.values() if r["score"]), key=lambda r: (-r["score"], r["name"]))[:limit]

    def browse_entities(self, query="", entity_type="", offset=0, limit=DEFAULT_BROWSE_LIMIT):
        """Read-only, bounded directory search; no model or RAG gate involved."""
        if not isinstance(query, str) or len(query) > MAX_BROWSE_QUERY_CHARS:
            raise ValueError("Invalid entity search")
        if entity_type and entity_type not in TYPES:
            raise ValueError("Unknown entity type")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_BROWSE_LIMIT:
            raise ValueError("Invalid page")
        conditions, params = [], []
        q = normalize(query)
        if entity_type:
            conditions.append("e.type=?")
            params.append(entity_type)
        if q:
            conditions.append("""(instr(e.normalized,?)>0 OR EXISTS (
                SELECT 1 FROM graph_alias ea WHERE ea.entity_id=e.id AND instr(ea.normalized,?)>0
                ) OR EXISTS (SELECT 1 FROM graph_assertion a WHERE
                    (a.subject=e.id OR a.target=e.id) AND (
                    instr(replace(a.predicate,'_',' '),?)>0 OR instr(lower(coalesce(a.value,'')),?)>0)))""")
            params.extend((q, q, q.replace("_", " "), q))
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.connect() as db:
            total = db.execute("SELECT COUNT(*) FROM graph_entity e" + where, params).fetchone()[0]
            items = [dict(row) for row in db.execute("""SELECT e.id,e.name,e.type,
                (SELECT COUNT(*) FROM graph_assertion a WHERE a.subject=e.id OR a.target=e.id) AS assertion_count
                FROM graph_entity e""" + where + " ORDER BY e.normalized,e.type,e.id LIMIT ? OFFSET ?",
                [*params, limit, offset])]
            types = [dict(row) for row in db.execute("SELECT type,COUNT(*) AS count FROM graph_entity GROUP BY type ORDER BY type")]
            stats = {"entities": sum(t["count"] for t in types),
                     "assertions": db.execute("SELECT COUNT(*) FROM graph_assertion").fetchone()[0],
                     "sources": db.execute("SELECT COUNT(*) FROM graph_support").fetchone()[0],
                     "chats": db.execute("SELECT COUNT(*) FROM finalized_chat").fetchone()[0],
                     "raw_entities": db.execute("SELECT COUNT(*) FROM entity").fetchone()[0],
                     "raw_assertions": db.execute("SELECT COUNT(*) FROM assertion").fetchone()[0],
                     "maintenance_pending": db.execute("SELECT COUNT(*) FROM maintenance_review WHERE state='pending'").fetchone()[0],
                     "maintenance_scan_pending": db.execute("SELECT COUNT(*) FROM maintenance_record WHERE notProcessed=1").fetchone()[0]}
        return {"entities": items, "types": types, "stats": stats, "total": total,
                "offset": offset, "limit": limit, "has_more": offset + len(items) < total}

    def entity_details(self, entity_id):
        if not isinstance(entity_id, str) or not re.fullmatch(r"[0-9a-f]{32}", entity_id):
            raise ValueError("Invalid entity ID")
        with self.connect() as db:
            mapped = db.execute("SELECT canonical_id FROM maintenance_entity_map WHERE id=?", (entity_id,)).fetchone()
            if mapped:
                entity_id = mapped[0]
            row = db.execute("""SELECT e.id,e.name,e.type,
                (SELECT COUNT(*) FROM graph_assertion a WHERE a.subject=e.id OR a.target=e.id) AS assertion_count
                FROM graph_entity e WHERE e.id=?""", (entity_id,)).fetchone()
            if not row:
                return None
            entity = dict(row)
            entity["aliases"] = [r[0] for r in db.execute(
                "SELECT DISTINCT alias FROM graph_alias WHERE entity_id=? ORDER BY alias LIMIT ?", (entity_id, MAX_DETAIL_ALIAS_ROWS))]
        assertions = self.inspect([entity_id], history=True, limit=ENTITY_DETAIL_ASSERTIONS, include_ids=True)
        return {"entity": entity, "assertions": assertions,
                "truncated": len(assertions) < entity["assertion_count"]}

    def inspect(self, entity_ids, *, exclude_chat_id=None, limit=DEFAULT_INSPECT_LIMIT, history=False, include_ids=False):
        ids = list(dict.fromkeys(entity_ids))[:MAX_INSPECT_ENTITIES]
        if not ids:
            return []
        with self.connect() as db:
            mapping = dict(db.execute("SELECT id,canonical_id FROM maintenance_entity_map"))
            ids = list(dict.fromkeys(mapping.get(ident, ident) for ident in ids))
            marks = ",".join("?" for _ in ids)
            rows = [dict(r) for r in db.execute(f"""
                SELECT a.*, e.name subject_name, t.name target_name,
                       s.chat_id,s.turn,s.role,s.quote,s.observed_at,s.replaces,s.confidence
                FROM graph_assertion a JOIN graph_entity e ON e.id=a.subject
                LEFT JOIN graph_entity t ON t.id=a.target JOIN graph_support s ON s.assertion_id=a.id
                WHERE (a.subject IN ({marks}) OR a.target IN ({marks}))
                AND (? IS NULL OR s.chat_id<>?)
                ORDER BY s.observed_at DESC,s.turn DESC,s.chat_id DESC
                LIMIT ?
                """, [*ids, *ids, exclude_chat_id, exclude_chat_id, MAX_INSPECT_SUPPORT_ROWS])]
        # Only an explicit user-sourced replacement retires older alternatives.
        # Derived at read time: deleting the correction restores older evidence.
        replacements = {}
        for r in rows:
            if r["replaces"] and r["role"] == "user":
                replacements.setdefault((r["subject"], r["predicate"]), r)
        results = {}
        for r in rows:
            cutoff = replacements.get((r["subject"], r["predicate"]))
            order = lambda x: (x["observed_at"], x["turn"], x["chat_id"])
            stale = bool(cutoff and r["kind"] == "property" and r["id"] != cutoff["id"]
                         and order(r) < order(cutoff))
            if stale and not history:
                continue
            if r["id"] not in results:
                results[r["id"]] = dict(id=r["id"], subject=r["subject_name"], predicate=r["predicate"],
                    kind=r["kind"], object=r["target_name"] if r["target"] else json.loads(r["value"]),
                    status="historical" if stale else "active", sources=[])
            entry = results[r["id"]]
            if include_ids:
                entry.update(subject_id=r["subject"], target_id=r["target"])
            if not stale:
                entry["status"] = "active"
            if len(entry["sources"]) < MAX_ASSERTION_SOURCES:
                entry["sources"].append({k: r[k] for k in ("chat_id", "turn", "role", "quote", "observed_at", "confidence")})
        return list(results.values())[:limit]

    def search(self, query, *, exclude_chat_id=None, history=False, limit=DEFAULT_SEARCH_LIMIT):
        seeds = self.lookup(query, SEARCH_SEED_LIMIT)
        ids = [r["id"] for r in seeds]
        # Property/solution terms can find subjects even when the user does not
        # mention a canonical name (e.g. "my CPU"). Avoid generic pronouns.
        stop = {"the", "what", "which", "how", "did", "have", "was", "with", "for",
                "about", "can", "you", "our", "have", "from", "and", "memory", "that"}
        words = [w for w in re.findall(r"[\w.+-]+", normalize(query)) if len(w) >= MIN_LOOKUP_TERM_CHARS and w not in stop][:MAX_RELATED_TERMS]
        if words and len(ids) < MIN_RELATED_ENTITIES:
            conditions = " OR ".join("(instr(a.predicate,?)>0 OR (a.kind='procedure' AND instr(lower(a.value),?)>0))" for _ in words)
            with self.connect() as db:
                extra = db.execute(f"""SELECT DISTINCT a.subject FROM graph_assertion a
                    WHERE ({conditions}) LIMIT ?""", [*[v for w in words for v in (w,w)], MAX_RELATED_SEARCH_ROWS])
                ids.extend(r[0] for r in extra)
        # Bounded one-hop neighborhood; no unrestricted graph expansion.
        return self.inspect(ids, exclude_chat_id=exclude_chat_id, limit=limit, history=history)
