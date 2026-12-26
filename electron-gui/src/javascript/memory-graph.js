/* Read-only knowledge browser. All database text is rendered as text, not HTML. */
(() => {
    "use strict";
    const PAGE_SIZE = 30;
    const SEARCH_DEBOUNCE_MS = 220;
    const $ = id => document.getElementById(id);
    const dialog = $("memory-graph-dialog");
    if (!dialog) return;
    const open = $("memory-graph-open"), query = $("kg-query"), type = $("kg-type");
    const list = $("kg-entities"), detail = $("kg-detail"), status = $("kg-list-status");
    const prev = $("kg-prev"), next = $("kg-next"), back = $("kg-back"), page = $("kg-page");
    const limit = PAGE_SIZE;
    let offset = 0, selected = null, listEpoch = 0, detailEpoch = 0, timer = null, trail = [];
    function node(tag, text = "", className = "") {
        const el = document.createElement(tag);
        el.textContent = text;
        if (className) el.className = className;
        return el;
    }
    function label(value) { return String(value || "").replace(/_/g, " "); }
    function showStats(stats = {}) {
        $("kg-stats").replaceChildren(...[
            ["entities", stats.raw_entities !== undefined ? "Entities (" + stats.raw_entities + " raw)" : "Entities"],
            ["assertions", stats.raw_assertions !== undefined ? "Assertions (" + stats.raw_assertions + " raw)" : "Assertions"], ["sources", "Evidence records"], ["chats", "Processed chats"]
        ].map(([key, title]) => {
            const el = node("div", "", "kg-stat");
            el.append(node("strong", Number(stats[key] || 0).toLocaleString()), node("span", title));
            return el;
        }));
    }
    function markSelected() {
        for (const button of list.querySelectorAll(".kg-entity")) {
            button.setAttribute("aria-current", String(button.dataset.entityId === selected));
        }
        back.hidden = trail.length === 0;
    }
    function linkedName(value, id) {
        if (!id || id === selected) return node("span", String(value));
        const button = node("button", String(value), "kg-link");
        button.type = "button";
        button.addEventListener("click", () => showEntity(id, true));
        return button;
    }
    function renderAssertion(a) {
        const card = node("article", "", "kg-assertion");
        const meta = node("div", "", "kg-meta");
        meta.append(node("span", label(a.kind), "kg-tag"),
            node("span", label(a.status), "kg-tag " + (a.status === "historical" ? "kg-historical" : "kg-active")));
        card.append(meta);
        const predicate = node("div", "", "kg-assertion-label");
        predicate.append(linkedName(a.subject, a.subject_id), document.createTextNode(" · " + label(a.predicate)));
        card.append(predicate);
        const value = node("div", "", "kg-value");
        value.append(a.kind === "relationship" ? linkedName(a.object, a.target_id) : node("span", String(a.object)));
        card.append(value);
        const sources = Array.isArray(a.sources) ? a.sources : [];
        if (sources.length) {
            const evidence = node("details", "", "kg-evidence");
            evidence.append(node("summary", "Evidence (" + sources.length + ")"));
            for (const s of sources) {
                const entry = node("div", "", "kg-source");
                entry.append(node("div", (s.role === "assistant" ? "Assistant report" : "User source") +
                    " · turn " + s.turn + (s.observed_at ? " · " + s.observed_at : ""), "kg-muted"),
                    node("blockquote", s.quote || ""),
                    node("div", "Chat: " + s.chat_id, "kg-muted"));
                evidence.append(entry);
            }
            card.append(evidence);
        }
        return card;
    }
    async function showEntity(id, navigate = false) {
        if (navigate && selected && selected !== id) trail.push(selected);
        selected = id;
        markSelected();
        const token = ++detailEpoch;
        detail.replaceChildren(node("p", "Loading entity…", "kg-empty"));
        try {
            const result = await window.electronAPI.inspectMemoryEntity(id);
            if (token !== detailEpoch || !dialog.open) return;
            if (!result || result.error || !result.entity) throw new Error("Entity unavailable");
            const e = result.entity;
            const head = node("div");
            head.append(node("h3", e.name), node("div", label(e.type) + " · " + e.assertion_count + " assertions", "kg-muted"));
            if (e.aliases && e.aliases.length) {
                const aliases = node("div", "", "kg-meta");
                aliases.append(node("span", "Aliases:", "kg-muted"), ...e.aliases.map(a => node("span", a, "kg-tag")));
                head.append(aliases);
            }
            detail.replaceChildren(head);
            for (const [kind, title] of [["property", "Properties"], ["relationship", "Relationships"], ["procedure", "Procedures"]]) {
                const group = result.assertions.filter(a => a.kind === kind);
                if (group.length) detail.append(node("h4", title + " (" + group.length + ")"), ...group.map(renderAssertion));
            }
            if (!result.assertions.length) detail.append(node("p", "No assertions for this entity.", "kg-empty"));
            if (result.truncated) detail.append(node("p", "Showing a bounded selection of assertions. Each assertion includes up to four sources.", "kg-muted"));
            detail.parentElement.scrollTop = 0;
        } catch (_) {
            if (token === detailEpoch && dialog.open) {
                const retry = node("button", "Retry");
                retry.type = "button"; retry.onclick = () => showEntity(id);
                detail.replaceChildren(node("p", "Could not load this entity. It may have been removed.", "kg-empty"), retry);
            }
        }
    }
    async function loadList(reset = false) {
        if (reset) { offset = 0; trail = []; }
        const token = ++listEpoch;
        status.textContent = "Loading…";
        prev.disabled = next.disabled = true;
        try {
            const result = await window.electronAPI.browseMemoryGraph({query: query.value.trim(), type: type.value, offset, limit});
            if (token !== listEpoch || !dialog.open) return;
            if (!result || result.error || !Array.isArray(result.entities)) throw new Error("Directory unavailable");
            showStats(result.stats);
            const selectedType = type.value;
            type.replaceChildren(new Option("All types", ""), ...result.types.map(t => new Option(label(t.type) + " (" + t.count + ")", t.type)));
            type.value = [...type.options].some(o => o.value === selectedType) ? selectedType : "";
            if (offset > 0 && !result.entities.length && result.total > 0) {
                offset = Math.floor((result.total - 1) / limit) * limit;
                return loadList();
            }
            status.textContent = result.total.toLocaleString() + (result.total === 1 ? " matching entity" : " matching entities");
            const reviews = Number(result.stats.maintenance_pending || 0);
            const scans = Number(result.stats.maintenance_scan_pending || 0);
            if (reviews || scans) status.textContent += " · " + reviews + " pending reviews, " + scans + " records awaiting scan (on quit)";
            page.textContent = result.total ? (offset + 1) + "–" + (offset + result.entities.length) : "0";
            prev.disabled = offset === 0;
            next.disabled = !result.has_more;
            list.replaceChildren(...result.entities.map(e => {
                const b = node("button", "", "kg-entity");
                b.type = "button"; b.dataset.entityId = e.id;
                b.append(node("strong", e.name), node("div", label(e.type) + " · " + e.assertion_count + " assertions", "kg-muted"));
                b.addEventListener("click", () => { trail = []; showEntity(e.id); });
                return b;
            }));
            list.scrollTop = 0;
            if (!result.entities.length) {
                selected = null; trail = []; ++detailEpoch; markSelected();
                list.append(node("p", result.stats.entities ? "No matching entities. Try a different search or type." : "No graph knowledge yet. Finalize a conversation to populate it.", "kg-empty"));
                detail.replaceChildren(node("p", "Select an entity to review its knowledge.", "kg-empty"));
            } else {
                const keep = result.entities.some(e => e.id === selected);
                showEntity(keep ? selected : result.entities[0].id);
            }
        } catch (_) {
            if (token === listEpoch && dialog.open) {
                status.textContent = "Knowledge directory unavailable. Use Refresh to retry.";
                page.textContent = "";
                list.replaceChildren();
                selected = null; ++detailEpoch; markSelected();
                detail.replaceChildren(node("p", "Unable to load the graph.", "kg-empty"));
            }
        }
    }
    open.addEventListener("click", () => {
        if (typeof setMenu === "function") setMenu(false);
        if (dialog.open) return;
        selected = null; trail = []; query.value = ""; type.value = "";
        list.replaceChildren(); detail.replaceChildren(node("p", "Loading knowledge…", "kg-empty"));
        dialog.showModal(); query.focus(); loadList(true);
    });
    $("kg-close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("close", () => {
        clearTimeout(timer); ++listEpoch; ++detailEpoch;
        const menuButton = $("header-menu-btn");
        if (menuButton) menuButton.focus();
    });
    query.addEventListener("input", () => {
        clearTimeout(timer); ++listEpoch; ++detailEpoch;
        prev.disabled = next.disabled = true;
        status.textContent = "Searching…";
        timer = setTimeout(() => loadList(true), SEARCH_DEBOUNCE_MS);
    });
    type.addEventListener("change", () => { clearTimeout(timer); loadList(true); });
    $("kg-refresh").addEventListener("click", () => { clearTimeout(timer); loadList(true); });
    prev.addEventListener("click", () => { offset = Math.max(0, offset - limit); loadList(); });
    next.addEventListener("click", () => { offset += limit; loadList(); });
    back.addEventListener("click", () => { if (trail.length) showEntity(trail.pop()); });
})();
