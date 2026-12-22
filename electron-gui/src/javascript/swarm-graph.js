/* Request-scoped live swarm dashboard. All content comes from backend_stage. */
(() => {
    "use strict";

    const SVG_NS = "http://www.w3.org/2000/svg";
    const ACTIVE_PHASES = new Set([
        "preflight", "starting assignment", "generating", "verifying",
        "waiting_for_approval", "request_package", "orchestrating", "dispatching",
        "dispatching worker", "waiting for worker events"
    ]);
    const STATUS_LABELS = {
        running: "Running", queued: "Queued", completed: "Completed",
        partial: "Partial", failed: "Failed", blocked: "Blocked",
        cancelled: "Cancelled", timed_out: "Timed out", error: "Error"
    };
    const PHASE_LABELS = {
        preflight: "Checking prerequisites", "starting assignment": "Starting assignment",
        generating: "Model working", verifying: "Verifying results", queued: "Waiting for a worker",
        preparing: "Preparing swarm", "attaching worker slots": "Attaching workers",
        orchestrating: "Orchestrating", dispatching: "Dispatching work",
        "dispatching worker": "Dispatching work", "waiting for worker events": "Waiting for workers",
        waiting_for_approval: "Waiting for approval", request_package: "Requesting package"
    };
    const asText = (value, fallback = "") => typeof value === "string" ? value : fallback;
    const asNumber = value => Number.isFinite(value) ? Math.max(0, value) : 0;
    const asList = value => Array.isArray(value) ? value : [];
    const readable = value => String(value || "unknown").replace(/[_-]+/g, " ");
    const phaseLabel = phase => PHASE_LABELS[phase] || readable(phase || "waiting for updates");
    const statusLabel = status => STATUS_LABELS[status] || readable(status || "running");
    const INACTIVE_PHASES = new Set(["queued", "waiting", "idle"]);
    const isActive = agent => Boolean(agent && !agent.done && agent.status === "running" &&
        !INACTIVE_PHASES.has(agent.phase));
    const statusClass = status => `status-${String(status || "running").replace(/[^a-z0-9_-]/gi, "-")}`;
    const short = (value, length = 42) => {
        const text = String(value || "");
        return text.length > length ? `${text.slice(0, length - 1)}…` : text;
    };

    function html(tag, className, content) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (content !== undefined) node.textContent = content;
        return node;
    }
    function svg(tag, attributes = {}) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
        return node;
    }
    function button(label, className) {
        const node = html("button", className, label);
        node.type = "button";
        return node;
    }

    function create(parent) {
        const root = html("section", "swarm-dashboard");
        root.setAttribute("aria-label", "Live swarm dashboard");
        root.hidden = true;

        const header = html("header", "swarm-dashboard-header");
        const heading = html("div", "swarm-dashboard-heading");
        heading.append(
            html("span", "swarm-dashboard-eyebrow", "LIVE SWARM"),
            html("strong", "swarm-dashboard-title", "Coordination")
        );
        const metrics = html("div", "swarm-dashboard-metrics");
        const activeMetric = html("span", "swarm-metric", "0 active");
        const doneMetric = html("span", "swarm-metric", "0 finished");
        metrics.append(activeMetric, doneMetric);
        const batchLabel = html("span", "swarm-dashboard-batch", "Connecting…");
        const toggle = button("⌄", "swarm-dashboard-toggle");
        toggle.setAttribute("aria-expanded", "false");
        toggle.setAttribute("aria-label", "Expand swarm dashboard");
        header.append(heading, metrics, batchLabel, toggle);

        const body = html("div", "swarm-dashboard-body");
        body.hidden = true;
        const tabs = html("nav", "swarm-dashboard-tabs");
        tabs.setAttribute("aria-label", "Swarm dashboard views");
        const tabButtons = new Map();
        const panels = new Map();
        const tabDefinitions = [
            ["graph", "Graph"], ["states", "Active states"], ["tools", "Tool calls"]
        ];
        for (const [id, label] of tabDefinitions) {
            const tab = button(label, "swarm-dashboard-tab");
            tab.dataset.tab = id;
            tab.setAttribute("role", "tab");
            tab.setAttribute("aria-selected", String(id === "graph"));
            tab.setAttribute("aria-controls", `swarm-panel-${id}`);
            tab.addEventListener("click", () => selectTab(id));
            tabs.appendChild(tab);
            tabButtons.set(id, tab);
            const panel = html("div", `swarm-dashboard-panel swarm-panel-${id}`);
            panel.id = `swarm-panel-${id}`;
            panel.setAttribute("role", "tabpanel");
            panel.hidden = id !== "graph";
            panels.set(id, panel);
            body.appendChild(panel);
        }
        body.insertBefore(tabs, panels.get("graph"));

        const graphPanel = panels.get("graph");
        const graphLayout = html("div", "swarm-graph-layout");
        const canvas = html("div", "swarm-graph-canvas");
        const inspector = html("aside", "swarm-edge-inspector");
        inspector.append(
            html("span", "swarm-inspector-eyebrow", "EDGE INSPECTOR"),
            html("strong", "swarm-inspector-title", "Select a connection"),
            html("p", "swarm-inspector-copy", "Control paths and real peer messages appear here.")
        );
        graphLayout.append(canvas, inspector);
        const legend = html("div", "swarm-graph-legend");
        for (const [className, label] of [
            ["control", "Orchestrator control"], ["pending", "Pending question"],
            ["reply", "Reply"], ["delivered", "Message delivered"]
        ]) {
            const item = html("span");
            item.append(html("i", `swarm-legend-line ${className}`), document.createTextNode(label));
            legend.appendChild(item);
        }
        graphPanel.append(graphLayout, legend);

        const statesPanel = panels.get("states");
        const stateList = html("div", "swarm-state-list");
        statesPanel.append(stateList);

        const toolsPanel = panels.get("tools");
        const toolToolbar = html("div", "swarm-tool-toolbar");
        const toolFilter = html("select", "swarm-tool-filter");
        toolFilter.setAttribute("aria-label", "Filter tool calls by agent");
        toolFilter.appendChild(html("option", "", "All agents"));
        toolFilter.value = "all";
        const toolCount = html("span", "swarm-tool-count", "0 calls");
        toolToolbar.append(toolFilter, toolCount);
        toolFilter.addEventListener("change", () => renderTools());
        const toolList = html("div", "swarm-tool-list");
        toolsPanel.append(toolToolbar, toolList);

        root.append(header, body);
        parent.appendChild(root);

        let agents = new Map();
        let phaseHistory = new Map();
        let telemetry = { tools: [], messages: [] };
        let selectedEdge = null;
        let selectedConnectionKey = null;
        let activeTab = "graph";
        let expanded = false;
        let frame = null;
        let pendingStage = null;
        let pendingTelemetry = null;
        let lastSignature = "";
        let finished = false;
        let hasPresented = false;

        function setExpanded(value) {
            expanded = value;
            body.hidden = !expanded;
            root.classList.toggle("expanded", expanded);
            toggle.setAttribute("aria-expanded", String(expanded));
            toggle.setAttribute("aria-label", expanded ? "Collapse swarm dashboard" : "Expand swarm dashboard");
        }
        toggle.addEventListener("click", () => setExpanded(!expanded));

        function selectTab(id) {
            if (!panels.has(id)) return;
            activeTab = id;
            for (const [key, tab] of tabButtons) {
                const selected = key === id;
                tab.classList.toggle("active", selected);
                tab.setAttribute("aria-selected", String(selected));
                tab.tabIndex = selected ? 0 : -1;
            }
            for (const [key, panel] of panels) panel.hidden = key !== id;
            if (id === "tools") renderTools();
        }
        selectTab("graph");

        function updateAgents(incoming, stageStatus, stageDone) {
            const next = new Map();
            for (const [rawName, rawAgent] of Object.entries(incoming)) {
                if (!rawAgent || typeof rawAgent !== "object" || Array.isArray(rawAgent)) continue;
                const name = asText(rawName).trim().slice(0, 80);
                if (!name) continue;
                const previous = agents.get(name);
                const agent = {
                    name,
                    kind: name === "orchestrator" ? "orchestrator" : "worker",
                    phase: asText(rawAgent.phase, "waiting"),
                    status: asText(rawAgent.status, "running"),
                    done: rawAgent.done === true,
                    used: asNumber(rawAgent.iterations_used),
                    allocated: asNumber(rawAgent.iterations_allocated),
                    changed: !previous || previous.phase !== asText(rawAgent.phase) ||
                        previous.status !== asText(rawAgent.status)
                };
                next.set(name, agent);
                if (agent.changed) {
                    const history = phaseHistory.get(name) || [];
                    const last = history[history.length - 1];
                    if (!last || last.phase !== agent.phase || last.status !== agent.status) {
                        history.push({ phase: agent.phase, status: agent.status, used: agent.used });
                        phaseHistory.set(name, history.slice(-8));
                    }
                }
            }
            agents = next;
            if (!agents.has("orchestrator")) {
                agents.set("orchestrator", {
                    name: "orchestrator", kind: "orchestrator", phase: "orchestrating",
                    status: asText(stageStatus, "running"), done: stageDone,
                    used: 0, allocated: 0, changed: true
                });
            }
        }

        function updateTelemetry(incoming) {
            if (!incoming || typeof incoming !== "object" || Array.isArray(incoming)) return;
            const tools = asList(incoming.tools).filter(item => item && typeof item === "object")
                .map(item => ({
                    key: asText(item.key) || `${asText(item.actor)}:${asText(item.id)}:${asText(item.name)}`,
                    id: asText(item.id), actor: asText(item.actor, "unknown"),
                    name: asText(item.name, "unknown"), arguments: asText(item.arguments),
                    result: asText(item.result), error: asText(item.error),
                    status: asText(item.status, "running"),
                    startedAt: Number.isFinite(item.started_at) ? item.started_at : 0,
                    finishedAt: Number.isFinite(item.finished_at) ? item.finished_at : 0,
                    duration: Number.isFinite(item.duration_ms) ? item.duration_ms : 0
                }));
            const messages = asList(incoming.messages).filter(item => item && typeof item === "object")
                .map(item => ({
                    id: item.id === undefined || item.id === null ? "" : String(item.id),
                    from: asText(item.from), to: asText(item.to), text: asText(item.text),
                    delivery: asText(item.delivery, "queued"),
                    replyTo: item.reply_to === undefined || item.reply_to === null ? null : String(item.reply_to)
                })).filter(item => item.from && item.to);
            telemetry = { tools, messages };
        }

        function messageKey(message) {
            return `${message.from}:${message.id}`;
        }
        function currentMessages() {
            const byKey = new Map();
            for (const message of telemetry.messages) byKey.set(messageKey(message), message);
            return [...byKey.values()];
        }
        function unansweredQuestions() {
            const messages = currentMessages();
            const answered = new Set(messages.filter(item => item.replyTo).map(item => item.replyTo));
            return messages.filter(item => !item.replyTo && !answered.has(item.id));
        }

        function layout(width, height) {
            const workers = [...agents.values()].filter(agent => agent.kind === "worker")
                .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
            const count = Math.max(1, workers.length);
            const centerX = width * 0.5;
            const centerY = height * 0.5;
            const radiusX = Math.min(width * 0.34, 260);
            const radiusY = Math.min(height * 0.34, 120);
            workers.forEach((agent, index) => {
                const angle = -Math.PI / 2 + index * Math.PI * 2 / count;
                agent.x = centerX + Math.cos(angle) * radiusX;
                agent.y = centerY + Math.sin(angle) * radiusY;
            });
            const orchestrator = agents.get("orchestrator");
            orchestrator.x = centerX;
            orchestrator.y = centerY;
            return workers;
        }

        function nodeSize(agent) {
            return agent.kind === "orchestrator" ? { width: 126, height: 64 } : { width: 150, height: 72 };
        }
        function borderPoint(center, toward, agent) {
            const dx = toward.x - center.x;
            const dy = toward.y - center.y;
            if (!dx && !dy) return { x: center.x, y: center.y };
            const size = nodeSize(agent);
            const scale = Math.min(
                dx ? (size.width / 2 + 3) / Math.abs(dx) : Infinity,
                dy ? (size.height / 2 + 3) / Math.abs(dy) : Infinity
            );
            return { x: center.x + dx * scale, y: center.y + dy * scale };
        }
        function edgeControl(from, to, bend = 0) {
            const dx = to.x - from.x;
            const dy = to.y - from.y;
            const length = Math.max(1, Math.hypot(dx, dy));
            return {
                x: (from.x + to.x) / 2 - dy / length * bend,
                y: (from.y + to.y) / 2 + dx / length * bend
            };
        }
        function edgePath(from, to, bend = 0) {
            const control = edgeControl(from, to, bend);
            return `M ${from.x} ${from.y} Q ${control.x} ${control.y} ${to.x} ${to.y}`;
        }
        function curveCrossesNode(from, control, to, node) {
            const { width, height } = nodeSize(node);
            const padding = 5;
            const left = node.x - width / 2 - padding;
            const right = node.x + width / 2 + padding;
            const top = node.y - height / 2 - padding;
            const bottom = node.y + height / 2 + padding;
            // Sampling the actual quadratic is sufficient here: these are short,
            // single-bend edges, and the conservative padding covers the stroke.
            for (let step = 0; step <= 48; step += 1) {
                const t = step / 48;
                const u = 1 - t;
                const x = u * u * from.x + 2 * u * t * control.x + t * t * to.x;
                const y = u * u * from.y + 2 * u * t * control.y + t * t * to.y;
                if (x > left && x < right && y > top && y < bottom) return true;
            }
            return false;
        }
        function peerEdgeBend(from, to, orchestrator, requestedBend) {
            const dx = to.x - from.x;
            const dy = to.y - from.y;
            const length = Math.max(1, Math.hypot(dx, dy));
            const nx = -dy / length;
            const ny = dx / length;
            const mx = (from.x + to.x) / 2;
            const my = (from.y + to.y) / 2;
            const away = nx * (mx - orchestrator.x) + ny * (my - orchestrator.y);
            const direction = away < 0 ? -1 : 1;
            let magnitude = Math.max(42, Math.abs(requestedBend));
            for (let attempt = 0; attempt < 12; attempt += 1) {
                const bend = direction * magnitude;
                const control = edgeControl(from, to, bend);
                const points = {
                    start: borderPoint(from, control, from),
                    end: borderPoint(to, control, to)
                };
                const pathControl = edgeControl(points.start, points.end, bend);
                if (!curveCrossesNode(points.start, pathControl, points.end, orchestrator)) return bend;
                magnitude *= 1.5;
            }
            return direction * magnitude;
        }
        function controlActivity(workerName) {
            let latest = null;
            for (const tool of telemetry.tools) {
                if (tool.actor !== "orchestrator") continue;
                let args = {};
                try { args = JSON.parse(tool.arguments || "{}"); } catch (_) { /* Keep malformed telemetry harmless. */ }
                const ids = [args.task_id, ...(Array.isArray(args.task_ids) ? args.task_ids : [])].filter(Boolean).map(String);
                const assignment = args.assignment || {};
                if (assignment.task_id) ids.push(String(assignment.task_id));
                const assignments = Array.isArray(args.assignments) ? args.assignments : [];
                for (const assignment of assignments) {
                    if (assignment && assignment.task_id) ids.push(String(assignment.task_id));
                }
                if (!ids.includes(workerName)) continue;
                latest = { ...tool, args, ids };
            }
            return latest;
        }

        function selectConnection(connection) {
            selectedConnectionKey = connection.key;
            selectedEdge = connection;
            inspector.replaceChildren();
            inspector.appendChild(html("span", "swarm-inspector-eyebrow", connection.kind.toUpperCase()));
            inspector.appendChild(html("strong", "swarm-inspector-title",
                `${connection.from} → ${connection.to}`));
            inspector.appendChild(html("p", "swarm-inspector-copy", connection.description));
            if (connection.detail) inspector.appendChild(html("p", "swarm-inspector-detail", connection.detail));
        }

        function makeEdge(connection, from, to, bend = 0) {
            const selected = selectedConnectionKey !== null && connection.key === selectedConnectionKey;
            if (selected) selectedEdge = connection;
            if (connection.kind !== "control") {
                bend = peerEdgeBend(from, to, agents.get("orchestrator"), bend);
            }
            const control = edgeControl(from, to, bend);
            // Clip against the curve tangent, not merely the center-to-center ray.
            const points = {
                start: borderPoint(from, control, from),
                end: borderPoint(to, control, to)
            };
            const d = edgePath(points.start, points.end, bend);
            const path = svg("path", {
                d,
                class: `swarm-edge ${connection.kind}${connection.active ? " active" : ""}${selected ? " selected" : ""}`,
                role: "button", tabindex: "0",
                "aria-label": `${connection.from} to ${connection.to}: ${connection.description}`
            });
            // A 3px transparent stroke adds at least 0.5px around the visible edge.
            const hitPath = svg("path", {
                d, class: "swarm-edge-hit", "aria-hidden": "true", tabindex: "-1"
            });
            const title = svg("title");
            title.textContent = `${connection.from} → ${connection.to}: ${connection.description}`;
            path.appendChild(title);
            const activate = () => selectConnection(connection);
            for (const target of [path, hitPath]) {
                target.addEventListener("click", activate);
                target.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    activate();
                }
                });
            }
            const group = svg("g", { class: "swarm-edge-group" });
            group.append(hitPath, path);
            if (connection.label) {
                const label = svg("text", {
                    x: (points.start.x + points.end.x) / 2,
                    y: (points.start.y + points.end.y) / 2 - 7,
                    class: "swarm-edge-label", "text-anchor": "middle"
                });
                label.textContent = connection.label;
                group.appendChild(label);
            }
            if (connection.kind !== "control") {
                const marker = svg("path", {
                    d: "M -7 -4 L 0 0 L -7 4", class: "swarm-edge-arrow",
                    transform: `translate(${points.end.x} ${points.end.y}) rotate(${Math.atan2(
                        points.end.y - control.y, points.end.x - control.x) * 180 / Math.PI})`
                });
                group.appendChild(marker);
            }
            canvas.querySelector("svg").appendChild(group);
        }

        function drawEdges() {
            const orchestrator = agents.get("orchestrator");
            for (const agent of agents.values()) {
                if (agent.kind !== "worker") continue;
                const activity = controlActivity(agent.name);
                const action = activity ? activity.name.replaceAll("_", " ") : "Control path";
                const connection = {
                    key: `control:orchestrator:${agent.name}`,
                    kind: "control", from: "orchestrator", to: agent.name,
                    label: activity ? action : "",
                    active: Boolean(activity && activity.status === "running"),
                    description: activity ? `${action} · ${phaseLabel(agent.phase)}` : `Control path · ${phaseLabel(agent.phase)}`,
                    detail: activity ? `${activity.status} · ${agent.used}/${agent.allocated} rounds` :
                        `${statusLabel(agent.status)} · ${agent.used}/${agent.allocated} rounds`
                };
                makeEdge(connection, orchestrator, agent);
            }
            const messages = currentMessages();
            const questions = unansweredQuestions();
            const pending = new Set(questions.filter(item => item.delivery !== "undelivered").map(messageKey));
            const undelivered = new Set(questions.filter(item => item.delivery === "undelivered").map(messageKey));
            const groups = new Map();
            for (const message of messages) {
                const key = `${message.from}:${message.to}`;
                if (!groups.has(key)) groups.set(key, []);
                groups.get(key).push(message);
            }
            let pairIndex = 0;
            for (const pair of groups.values()) {
                const from = agents.get(pair[0].from);
                const to = agents.get(pair[0].to);
                if (!from || !to) continue;
                const pendingMessage = pair.find(message => pending.has(messageKey(message)));
                const failedMessage = pair.find(message => undelivered.has(messageKey(message)));
                const latest = pair[pair.length - 1];
                const isReply = Boolean(latest.replyTo);
                const kind = pendingMessage ? "pending" : failedMessage ? "undelivered" :
                    isReply ? "reply" : "delivered";
                const question = pendingMessage || failedMessage || latest;
                const connection = {
                    key: `message:${messageKey(question)}`,
                    kind, from: question.from, to: question.to,
                    label: pendingMessage ? `Q${question.id} pending` : failedMessage ?
                        `Q${question.id} undelivered` : `${isReply ? "R" : "M"}${question.id} ${question.delivery}`,
                    description: pendingMessage ? `Pending question #${question.id} · ${question.delivery}` :
                        failedMessage ? `Undelivered question #${question.id}` :
                        `Message #${question.id} · ${question.delivery}`,
                    detail: question.text || "No message preview"
                };
                makeEdge(connection, from, to, pairIndex % 2 ? 42 : -42);
                pairIndex += 1;
            }
        }

        function drawNodes() {
            const graph = canvas.querySelector("svg");
            for (const agent of agents.values()) {
                const orchestrator = agent.kind === "orchestrator";
                const group = svg("g", {
                    class: `swarm-node ${agent.kind} ${statusClass(agent.status)}${isActive(agent) ? " active" : ""}${agent.done ? " done" : ""}`,
                    transform: `translate(${agent.x} ${agent.y})`,
                    role: "listitem",
                    "aria-label": `${agent.name}: ${phaseLabel(agent.phase)}, ${statusLabel(agent.status)}`
                });
                const { width, height } = nodeSize(agent);
                group.appendChild(svg("rect", {
                    x: -width / 2, y: -height / 2, width, height, rx: 12, class: "swarm-node-box"
                }));
                const tooltip = svg("title");
                tooltip.textContent = `${agent.name} · ${phaseLabel(agent.phase)} · ${statusLabel(agent.status)}`;
                group.appendChild(tooltip);
                const name = svg("text", { x: 0, y: -10, class: "swarm-node-name", "text-anchor": "middle" });
                name.textContent = agent.name;
                const phase = svg("text", { x: 0, y: 8, class: "swarm-node-phase", "text-anchor": "middle" });
                phase.textContent = short(phaseLabel(agent.phase), 24);
                group.append(name, phase);
                if (!orchestrator) {
                    const progress = svg("text", {
                        x: 0, y: 25, class: "swarm-node-progress", "text-anchor": "middle"
                    });
                    progress.textContent = agent.allocated
                        ? `${agent.used}/${agent.allocated} rounds · ${statusLabel(agent.status)}`
                        : statusLabel(agent.status);
                    group.appendChild(progress);
                }
                graph.appendChild(group);
            }
        }

        function drawGraph() {
            const workers = [...agents.values()].filter(agent => agent.kind === "worker");
            const width = Math.max(520, canvas.clientWidth || 520);
            const height = Math.max(250, Math.min(390, 190 + workers.length * 28));
            layout(width, height);
            canvas.replaceChildren();
            const graph = svg("svg", {
                class: "swarm-graph-svg", viewBox: `0 0 ${width} ${height}`,
                width, height, role: "list",
                "aria-label": `Orchestrator connected to ${workers.length} workers`
            });
            canvas.appendChild(graph);
            drawEdges();
            drawNodes();
        }

        function drawStates() {
            stateList.replaceChildren();
            const ordered = [...agents.values()].sort((a, b) => {
                if (a.kind !== b.kind) return a.kind === "orchestrator" ? -1 : 1;
                return a.name.localeCompare(b.name, undefined, { numeric: true });
            });
            for (const agent of ordered) {
                const card = html("article", `swarm-agent-card ${agent.kind} ${statusClass(agent.status)}${isActive(agent) ? " active" : ""}${agent.done ? " done" : ""}`);
                const row = html("div", "swarm-activity-row");
                row.append(
                    html("span", "swarm-activity-dot"),
                    html("span", "swarm-activity-name", agent.name),
                    html("span", "swarm-activity-phase", phaseLabel(agent.phase)),
                    html("span", "swarm-activity-state", statusLabel(agent.status))
                );
                card.appendChild(row);
                const progress = html("div", "swarm-agent-progress");
                const track = html("span", "swarm-progress-track");
                const ratio = agent.allocated ? Math.min(1, agent.used / agent.allocated) : 0;
                track.style.setProperty("--swarm-progress", String(ratio * 100));
                track.appendChild(html("i"));
                progress.append(track, html("span", "", `${agent.used}/${agent.allocated || "–"} rounds`));
                card.appendChild(progress);
                const history = phaseHistory.get(agent.name) || [];
                if (history.length) {
                    const timeline = html("div", "swarm-phase-history");
                    for (const entry of history.slice(-5)) {
                        const step = html("span", "swarm-phase-step", phaseLabel(entry.phase));
                        step.title = `${phaseLabel(entry.phase)} · ${statusLabel(entry.status)}` +
                            (entry.used ? ` · round ${entry.used}` : "");
                        timeline.appendChild(step);
                    }
                    card.appendChild(timeline);
                }
                stateList.appendChild(card);
            }
        }

        function renderTools() {
            const filter = toolFilter.value;
            const options = [...new Set(telemetry.tools.map(tool => tool.actor))].sort();
            const current = filter;
            const allOption = html("option", "", "All agents");
            allOption.value = "all";
            toolFilter.replaceChildren(allOption);
            for (const actor of options) {
                const option = html("option", "", actor);
                option.value = actor;
                toolFilter.appendChild(option);
            }
            toolFilter.value = options.includes(current) ? current : "all";
            const tools = telemetry.tools.filter(tool => toolFilter.value === "all" || tool.actor === toolFilter.value)
                .slice().reverse();
            toolCount.textContent = `${tools.length} call${tools.length === 1 ? "" : "s"}`;
            toolList.replaceChildren();
            if (!tools.length) {
                toolList.appendChild(html("p", "swarm-dashboard-empty",
                    "No tool events reported yet. Worker and orchestrator calls will appear here."));
                return;
            }
            for (const tool of tools) {
                const item = html("article", `swarm-tool-item ${statusClass(tool.status)}`);
                const top = html("div", "swarm-tool-item-top");
                top.append(
                    html("span", "swarm-tool-actor", tool.actor),
                    html("strong", "swarm-tool-name", tool.name),
                    html("span", "swarm-tool-status", statusLabel(tool.status))
                );
                item.appendChild(top);
                if (tool.arguments) item.appendChild(html("code", "swarm-tool-arguments", short(tool.arguments, 240)));
                const output = tool.error || tool.result;
                if (output) item.appendChild(html("p", "swarm-tool-result", short(output, 240)));
                const timing = tool.duration ? `${tool.duration.toFixed(1)} ms` :
                    tool.status === "running" ? "In progress" : "";
                if (timing) item.appendChild(html("span", "swarm-tool-timing", timing));
                toolList.appendChild(item);
            }
        }

        function draw() {
            frame = null;
            if (!pendingStage || !root.isConnected) return;
            const stage = pendingStage;
            pendingStage = null;
            if (stage.agents && typeof stage.agents === "object" && !Array.isArray(stage.agents)) {
                updateAgents(stage.agents, asText(stage.status, "running"), stage.done === true);
            }
            if (stage.telemetry && typeof stage.telemetry === "object" && !Array.isArray(stage.telemetry)) {
                pendingTelemetry = stage.telemetry;
            }
            if (pendingTelemetry) updateTelemetry(pendingTelemetry);
            pendingTelemetry = null;
            const signature = JSON.stringify({
                batch: asText(stage.batch_id), done: stage.done === true,
                status: asText(stage.status), agents: [...agents.values()],
                history: [...phaseHistory.entries()], telemetry
            });
            if (signature === lastSignature) return;
            lastSignature = signature;
            if (!hasPresented) {
                hasPresented = true;
                setExpanded(true);
            }
            root.hidden = false;
            root.dataset.batch = asText(stage.batch_id);
            root.dataset.status = asText(stage.status, "running");
            root.classList.toggle("is-finished", stage.done === true);
            const currentBatch = asText(stage.batch_id);
            batchLabel.textContent = currentBatch ? `Batch ${currentBatch.slice(0, 8)}` : "Live batch";

            const workers = [...agents.values()].filter(agent => agent.kind === "worker");
            const activeCount = workers.filter(isActive).length;
            const doneCount = workers.filter(agent => agent.done).length;
            activeMetric.textContent = `${activeCount} active`;
            doneMetric.textContent = `${doneCount}/${workers.length} finished`;
            if (stage.done === true) activeMetric.textContent = "Session finished";

            drawGraph();
            drawStates();
            renderTools();
        }

        function schedule() {
            if (frame !== null) return;
            frame = requestAnimationFrame(draw);
        }

        return {
            update(stage) {
                if (finished || !stage || typeof stage !== "object") return;
                if (stage.telemetry && typeof stage.telemetry === "object" && !Array.isArray(stage.telemetry)) {
                    pendingTelemetry = stage.telemetry;
                }
                pendingStage = stage;
                schedule();
            },
            finish() {
                if (frame !== null) cancelAnimationFrame(frame);
                frame = null;
                if (pendingStage && root.isConnected) draw();
                pendingStage = null;
                pendingTelemetry = null;
                finished = true;
                root.classList.add("is-finished");
                if (!hasPresented) {
                    root.hidden = false;
                    summaryFallback();
                }
            },
            destroy() {
                finished = true;
                if (frame !== null) cancelAnimationFrame(frame);
                root.remove();
            },
            get element() { return root; }
        };

        function summaryFallback() {
            activeMetric.textContent = "Session ended";
            doneMetric.textContent = `${[...agents.values()].filter(agent => agent.done).length} finished`;
            batchLabel.textContent = "No live updates";
        }
    }

    window.SwarmGraph = { create };
})();
