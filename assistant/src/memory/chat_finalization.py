"""Recover metadata for already durable conversations."""
import json
import hashlib
import logging
from datetime import datetime


def finalize_saved_chat(assistant, saved_id, extract_turns, build_summary_transcript):
    """Finalize a persisted chat, without modifying the live conversation."""
    with assistant.finalize_lock:
        stored = assistant.memory.history.get(ids=[saved_id], include=["documents", "metadatas"])
        if not stored.get("ids"):
            return
        metadata = dict(stored["metadatas"][0] or {})
        if not metadata.get("notSaved"):
            return
        document = stored["documents"][0]
        turns = extract_turns(json.loads(document))
        revision = hashlib.sha256(document.encode("utf-8")).hexdigest()
        # Individual completed phases are durable. A graph failure must not
        # repeat expensive title/profile calls or lose the saved conversation.
        if metadata.get("observer_summary_revision") != revision:
            generated = assistant.make_chat_summary(build_summary_transcript(turns))
            if not metadata.get("manual_title"):
                metadata["title"] = generated["title"]
            metadata["snippet"] = generated["snippet"]
            metadata["observer_summary_revision"] = revision
            assistant.memory.history.update(ids=[saved_id], metadatas=[metadata])
        inputs = json.loads(metadata.get("pending_profile_inputs", "[]"))
        if inputs:
            assistant.auto_update_profile("\n\n".join(inputs))
            metadata["pending_profile_inputs"] = "[]"
            assistant.memory.history.update(ids=[saved_id], metadatas=[metadata])
        assistant.finalize_knowledge(saved_id, turns, metadata)
        metadata["notSaved"] = 0
        assistant.memory.update_turn_metadata(saved_id, metadata)
        assistant.memory.history.update(ids=[saved_id], metadatas=[metadata])



def process_pending_chats(assistant, extract_turns, build_summary_transcript, *, release_observer=False):
    """Recover/finalize all dirty chats in chronological order with one resident Observer."""
    pending = assistant.memory.history.get(include=["metadatas"], where={"notSaved": 1})
    entries = sorted(zip(pending.get("ids") or [], pending.get("metadatas") or []),
                     key=lambda entry: entry[1].get("updated_at", ""))
    failed = []
    try:
        for saved_id, _ in entries:
            try:
                finalize_saved_chat(assistant, saved_id, extract_turns, build_summary_transcript)
            except Exception:
                failed.append(saved_id)
                logging.exception("Observer finalization failed for %s; remains pending", saved_id)
    finally:
        if entries and release_observer:
            assistant.llm.resources.acquire("none")
    return failed


def process_pending_graphs(assistant, *, embed_factory=None):
    """Separate shutdown maintenance; never called from chat finalization/startup."""
    from memory.graph_maintenance import resolve_pending_graphs
    with assistant.finalize_lock:
        try:
            if embed_factory is None:
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
                # Same model/cache as Chroma's default embedding function,
                # with one resident CPU instance for this maintenance pass.
                embed_factory = lambda: ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
            embedding = embed_factory()
            embed = lambda texts: embedding(input=texts)
        except Exception:
            logging.exception("Graph maintenance embedder unavailable; lexical fallback")
            embed = None
        return resolve_pending_graphs(assistant.memory.graph, assistant.memory.profile_cache,
                                      assistant.llm.graph_observer_completion, embed)


def persist_session(assistant, chat_id, get_current_chat_turns, serialize_turns, normalize_pin_value, bind_saved_chat):
    """Persist the current runtime transcript without finalizing the session."""

    with assistant.finalize_lock:
        if (
            chat_id
            and assistant.current_chat_id
            and chat_id != assistant.current_chat_id
        ):
            return {
                "status": "error",
                "message": "Requested chat_id does not match the active chat.",
            }, 409

        turns = get_current_chat_turns()

        messages_to_save = []

        for turn in turns:
            for message in turn["turn"]:
                if not isinstance(message, dict):
                    continue

                role = message.get("role")
                content = message.get("content", "")

                if (
                    role in {"user", "assistant"}
                    and isinstance(content, str)
                ):
                    messages_to_save.append({
                        "role": role,
                        "content": content,
                    })

        if not messages_to_save:
            return {
                "status": "ignored",
                "message": "No memory to save",
            }, 200

        full_transcript = serialize_turns(turns)

        effective_chat_id = (
            chat_id
            or assistant.current_chat_id
            or ""
        ).strip() or None

        existing_meta = {}
        existing_document = None

        if effective_chat_id:
            try:
                existing = assistant.memory.history.get(
                    ids=[effective_chat_id],
                    include=["documents", "metadatas"],
                )

                if existing.get("ids") and existing.get("metadatas"):
                    existing_document = existing["documents"][0]
                    existing_meta = dict(
                        existing["metadatas"][0] or {}
                    )
                else:
                    effective_chat_id = None

            except Exception as e:
                print(
                    "[Persist]: Could not load existing metadata: "
                    f"{e}"
                )
                return {"status": "error", "message": "Could not read saved chat"}, 500

        now = datetime.now().isoformat(timespec="microseconds")

        compacted_data = assistant.compacted_short_term_memory

        if not compacted_data:
            compacted_data = existing_meta.get(
                "compacted_data",
                "",
            )

        if isinstance(compacted_data, list):
            compacted_data = "".join(compacted_data)

        if not isinstance(compacted_data, str):
            compacted_data = str(compacted_data)

        metadata = dict(existing_meta)
        pending = json.loads(existing_meta.get("pending_profile_inputs", "[]"))
        pending.extend(assistant.pending_profile_inputs)
        dirty = existing_document != full_transcript or bool(assistant.pending_profile_inputs)
        generic_number = existing_meta.get("generic_number", 0)
        if not effective_chat_id:
            all_meta = assistant.memory.history.get(include=["metadatas"]).get("metadatas") or []
            generic_number = 1 + max((int((meta or {}).get("generic_number", 0)) for meta in all_meta), default=0)
        metadata.update({
            "notSaved": int(bool(existing_meta.get("notSaved", 0) or dirty)),
            "pending_profile_inputs": json.dumps(pending, ensure_ascii=False),
            "generic_number": generic_number,
            # Preserve the existing summary during a normal save.
            "title": str(
                existing_meta.get("title")
                or f"New Chat {generic_number}"
            ),
            "snippet": str(
                existing_meta.get("snippet")
                or "Awaiting Observer summary"
            ),
            "pinned": normalize_pin_value(
                existing_meta.get("pinned", 0)
            ),
            "created_at": str(
                existing_meta.get("created_at")
                or existing_meta.get("timestamp")
                or now
            ),
            "updated_at": now,
            "timestamp": now,
            "compacted_data": compacted_data,
            "last_compacted_turn": int(
                assistant.last_compacted_turn
            ),
        })

        # Keep the currently displayed summary synchronized with
        # whatever metadata is already stored.
        assistant.summary = {
            "title": metadata["title"],
            "snippet": metadata["snippet"],
        }

        if effective_chat_id:
            if not dirty:
                metadata["updated_at"] = existing_meta.get("updated_at", now)
                metadata["timestamp"] = existing_meta.get("timestamp", now)
                assistant.memory.history.update(ids=[effective_chat_id], metadatas=[metadata])
            elif not assistant.memory.update_history(
                chat_id=effective_chat_id,
                text=full_transcript,
                metadata=metadata,
            ):
                return {
                    "status": "error",
                    "message": "Failed to update stored chat",
                }, 500

            saved_id = effective_chat_id

        else:
            saved_id = assistant.memory.add_history(
                full_transcript,
                metadata,
            )

        previous_sandbox_context = (
            assistant.current_chat_id
            or assistant.sandbox_context_id
        )
        assistant.current_chat_id = saved_id
        # Inputs are now durable; subsequent checkpoints append only new ones.
        assistant.pending_profile_inputs.clear()
        bind_saved_chat(previous_sandbox_context, saved_id)

        return {
            "status": "success",
            "chat_id": saved_id,
        }, 200
