// Main assistant work journal. Thinking tokens and swarm topology remain separate.
(function (root) {
    const MAX_TEXT_CHARS = 20000;
    const TICK_MS = 500;
    const clock = () => performance.now();
    const elapsed = ms => {
        const seconds = Math.floor(ms / 1000);
        return seconds < 60 ? seconds + "s" : Math.floor(seconds / 60) + "m " + seconds % 60 + "s";
    };
    function create(parent) {
        const box = document.createElement("div");
        box.className = "msg assistant work-timeline";
        box.hidden = true;
        parent.appendChild(box);
        const stages = new Map(), nodes = new Map(), calls = new Map();
        let activeStage = null, activeNode = null, text = null;
        function group(container, title, cls) {
            const el = document.createElement("details");
            el.className = cls;
            el.open = true;
            const summary = document.createElement("summary");
            const label = document.createElement("span");
            label.textContent = title;
            const state = document.createElement("span");
            state.className = "work-state";
            const timer = document.createElement("span");
            timer.className = "work-timer";
            summary.append(label, state, timer);
            const body = document.createElement("div");
            body.className = "work-body";
            el.append(summary, body);
            container.appendChild(el);
            return {el, body, state, timer, total: 0, since: null};
        }
        function setState(g, status) {
            g.state.dataset.status = status || "";
            g.state.textContent = (g.source ? g.source + " · " : "") + (status || "");
        }
        function tick() {
            for (const g of [...stages.values(), ...nodes.values()]) {
                g.timer.textContent = elapsed(g.total + (g.since === null ? 0 : clock() - g.since));
            }
        }
        function stop(g) {
            if (g && g.since !== null) {
                g.total += clock() - g.since;
                g.since = null;
            }
        }
        function start(g) {
            if (g && g.since === null) g.since = clock();
        }
        function target(e) {
            const stageKey = JSON.stringify([e.task_id || "", e.stage_id || ""]);
            if (!stages.has(stageKey)) {
                const wrapper = document.createElement("div");
                box.appendChild(wrapper);
                const g = group(wrapper, e.stage_title || "General work", "work-stage");
                g.commentary = wrapper;
                stages.set(stageKey, g);
            }
            const stage = stages.get(stageKey);
            let node = null;
            if (e.node_id) {
                const key = JSON.stringify([stageKey, e.node_id, e.attempt || 0]);
                if (!nodes.has(key)) nodes.set(key, group(stage.body,
                    (e.node_title || e.node_id) + (e.attempt > 1 ? " · attempt " + e.attempt : ""), "work-node"));
                node = nodes.get(key);
            }
            return {stage, node};
        }
        function update(e) {
            if (e.kind === "round") {
                const {stage, node} = target(e);
                for (const s of e.stages || []) {
                    const g = stages.get(JSON.stringify([e.task_id || "", s.id]));
                    if (g) setState(g, s.status);
                }
                for (const n of e.nodes || []) {
                    for (const [key, g] of nodes) {
                        const [sk, id, attempt] = JSON.parse(key);
                        if (id === n.id && JSON.parse(sk)[0] === (e.task_id || "") && attempt === (n.attempts || 0)) {
                            setState(g, n.status);
                        }
                    }
                }
                if (activeNode !== node) stop(activeNode);
                if (activeStage !== stage) stop(activeStage);
                activeStage = stage;
                activeNode = node;
                start(stage);
                start(node);
                text = null;
            } else if (e.kind === "call") {
                const {stage, node} = target(e);
                let entry = calls.get(e.call_id);
                if (!entry) {
                    entry = document.createElement("div");
                    entry.className = "work-call";
                    (node || stage).body.appendChild(entry);
                    calls.set(e.call_id, entry);
                }
                const status = e.status === "returned" ? "returned" : e.status;
                entry.textContent = (e.label || e.tool) + (e.label !== e.tool ? " · " + e.tool : "") +
                    " · " + status + (typeof e.elapsed === "number" ? " · " + elapsed(e.elapsed * 1000) : "");
                entry.dataset.status = status;
                entry.dataset.taskControl = String(e.task_control === true);
                text = null;
                box.hidden = false;
            }
            tick();
        }
        function append(value) {
            if (!activeStage || !value) return;
            const body = activeStage.commentary;
            if (!text || text.parentNode !== body) {
                text = document.createElement("div");
                text.className = "work-commentary";
                body.appendChild(text);
            }
            if (text.textContent.length < MAX_TEXT_CHARS) {
                text.textContent += value.slice(0, MAX_TEXT_CHARS - text.textContent.length);
            }
            box.hidden = false;
        }
        const interval = setInterval(tick, TICK_MS);
        return {update, append, transition(summary, status) {
                if (!activeStage) return;
                stop(activeNode); stop(activeStage);
                activeStage.source = /^(MODEL|BACKEND) ·/.exec(summary || "")?.[1] || "";
                setState(activeStage, status);
                activeStage.state.title = summary || "";
                tick();
            }, hide() { box.hidden = true; },
            show() { if (calls.size || box.textContent.trim()) box.hidden = false; },
            finish() { stop(activeNode); stop(activeStage); tick(); clearInterval(interval); }};
    }
    root.WorkTimeline = {create, elapsed};
    if (typeof module !== "undefined") module.exports = root.WorkTimeline;
})(typeof window !== "undefined" ? window : globalThis);
