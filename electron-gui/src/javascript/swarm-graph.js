/* Request-scoped live swarm dashboard. All content comes from backend_stage. */
(() => {
    "use strict";

    const SVG_NS = "http://www.w3.org/2000/svg";
    const ACTIVITY_ANIMATION_MS = 5000;
    const ANIMATION_FRAME_MS = 16;
    const MAX_TOOL_NAME_CHARS = 80;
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
        graphPanel.append(graphLayout);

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
        let lastStage = null;
        let pendingTelemetry = null;
        let lastSignature = "";
        let animationTimer = null;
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
                const name = asText(rawName).trim().slice(0, MAX_TOOL_NAME_CHARS);
                if (!name) continue;
                const previous = agents.get(name);
                const agent = {
                    name,
                    kind: name === "orchestrator" ? "orchestrator" : "worker",
                    workerType: asText(rawAgent.worker_type, "standard"),
                    phase: asText(rawAgent.phase, "waiting"),
                    status: asText(rawAgent.status, "running"),
                    done: rawAgent.done === true,
                    collected: rawAgent.collected === true || Boolean(rawAgent.disposition),
                    used: asNumber(rawAgent.iterations_used),
                    allocated: asNumber(rawAgent.iterations_allocated),
                    budget: rawAgent.budget || null,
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
                    startedAt: Number.isFinite(item.started_at) ?
                        (item.started_at < 1e12 ? item.started_at * 1000 : item.started_at) : 0,
                    finishedAt: Number.isFinite(item.finished_at) ?
                        (item.finished_at < 1e12 ? item.finished_at * 1000 : item.finished_at) : 0,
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
        function collectionSucceeded(activity, workerName) {
            if (!activity || activity.actor !== "orchestrator" || activity.status !== "completed" || activity.error) return false;
            if (!["collect_worker", "collect_workers"].includes(activity.name)) return false;
            let args = activity.args;
            if (!args) {
                try { args = JSON.parse(activity.arguments || "{}"); } catch (_) { return false; }
            }
            const requested = activity.name === "collect_worker" ?
                [args.task_id] : asList(args.task_ids);
            if (!requested.map(String).includes(workerName)) return false;
            const rawResult = typeof activity.result === "string" ? activity.result : "";
            let result = activity.result;
            if (typeof result === "string") {
                try { result = JSON.parse(result); } catch (_) { result = null; }
            }
            // Telemetry previews can truncate long JSON results. A completed
            // single collection still proves success when its review flag is
            // visible in the preview; batch results must match the target task.
            if (activity.name === "collect_worker") {
                if (result && typeof result === "object") {
                    return result.reviewed === true || result.already_reviewed === true;
                }
                return /"(?:reviewed|already_reviewed)"\s*:\s*true/.test(rawResult);
            }
            if (result && typeof result === "object") {
                // Batch collection returns one result per requested task. A failed
                // or skipped item must not remove that worker's box.
                const item = asList(result.results).find(entry => entry && String(entry.task_id) === workerName);
                return Boolean(item && (item.reviewed === true || item.already_reviewed === true));
            }
            const escaped = workerName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
            const truncatedItem = new RegExp(
                `"task_id"\\s*:\\s*"${escaped}"[\\s\\S]{0,300}?"(?:reviewed|already_reviewed)"\\s*:\\s*true`
            );
            return truncatedItem.test(rawResult);
        }

        function isCollectedWorker(agent) {
            if (!agent || agent.kind !== "worker") return false;
            if (agent.collected) return true;
            return controlActivities(agent.name).some(activity => collectionSucceeded(activity, agent.name));
        }

        function visibleWorkers() {
            return [...agents.values()].filter(agent => agent.kind === "worker" && !isCollectedWorker(agent));
        }

        function layout(width, height) {
            const workers = visibleWorkers().sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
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

        function orchestratorPosition(width, height) {
            const orchestrator = agents.get("orchestrator");
            orchestrator.x = width * 0.5;
            orchestrator.y = height * 0.68;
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
        function peerEdgeBend(from, to, orchestrator, lane = 0) {
            const dx = to.x - from.x;
            const dy = to.y - from.y;
            const length = Math.max(1, Math.hypot(dx, dy));
            const nx = -dy / length;
            const ny = dx / length;
            const mx = (from.x + to.x) / 2;
            const my = (from.y + to.y) / 2;
            const away = nx * (mx - orchestrator.x) + ny * (my - orchestrator.y);
            // Reverse directions use opposite signs to stay on the same
            // geometric side; increasing lane magnitudes prevent overlap.
            const direction = away < 0 ? -1 : 1;
            let magnitude = 48;
            let safeMagnitude = null;
            for (let attempt = 0; attempt < 12; attempt += 1) {
                const bend = direction * magnitude;
                const control = edgeControl(from, to, bend);
                const points = {
                    start: borderPoint(from, control, from),
                    end: borderPoint(to, control, to)
                };
                const pathControl = edgeControl(points.start, points.end, bend);
                if (!curveCrossesNode(points.start, pathControl, points.end, orchestrator)) {
                    safeMagnitude = magnitude;
                    break;
                }
                magnitude += 30;
            }
            // Find one curve that clears the orchestrator, then offset each
            // conversation from it. Otherwise two lanes can converge on the
            // same first safe magnitude and become indistinguishable.
            const base = safeMagnitude === null ? magnitude : safeMagnitude;
            return direction * (base + Math.max(0, lane) * 30);
        }

        const CONTROL_ACTIONS = {
            inspect_worker: "inspect", review_worker: "inspect",
            collect_worker: "collect", collect_workers: "collect",
            interrupt_worker: "cancel", cancel_task: "cancel",
            resume_task: "resume", resume_worker: "resume"
        };
        const CONTROL_COLORS = {
            inspect: "blue", collect: "blue", resume: "green", cancel: "red"
        };

        function controlTargets(activity) {
            const args = activity.args || {};
            const ids = [args.task_id, ...(Array.isArray(args.task_ids) ? args.task_ids : [])]
                .filter(Boolean).map(String);
            const assignment = args.assignment || {};
            const assignments = Array.isArray(args.assignments) ? args.assignments : [assignment];
            for (const item of assignments) {
                if (!item || typeof item !== "object") continue;
                if (item.task_id) ids.push(String(item.task_id));
                if (item.id) ids.push(String(item.id));
                if (item.worker_id) ids.push(String(item.worker_id));
                if (item.resume_from && item.resume_from.agent_id) {
                    ids.push(String(item.resume_from.agent_id));
                }
            }
            if (args.worker_id) ids.push(String(args.worker_id));
            if (args.resume_from && args.resume_from.agent_id) {
                ids.push(String(args.resume_from.agent_id));
            }
            // Dispatch arguments contain slot IDs, not the agent IDs created
            // by the scheduler. The completed tool result contains the mapping.
            if (activity.result) {
                let result = activity.result;
                if (typeof result === "string") {
                    try { result = JSON.parse(result); } catch (_) { result = null; }
                }
                const accepted = result && Array.isArray(result.accepted) ? result.accepted : [];
                for (const item of accepted) {
                    if (!item || typeof item !== "object") continue;
                    if (item.task_id) ids.push(String(item.task_id));
                    if (item.id) ids.push(String(item.id));
                }
            }
            return [...new Set(ids)];
        }

        function isCancelActivity(activity) {
            if (activity.name === "interrupt_worker" || activity.name === "cancel_task") return true;
            if (activity.name !== "review_worker") return false;
            try {
                const args = typeof activity.args === "string" ? JSON.parse(activity.args) : activity.args;
                return Boolean(args && args.decision === "interrupt");
            } catch (_) { return false; }
        }

        function isResumeActivity(activity) {
            if (activity.name === "resume_task" || activity.name === "resume_worker") return true;
            if (activity.name !== "delegate_worker" && activity.name !== "delegate_workers") return false;
            const args = activity.args || {};
            const assignments = Array.isArray(args.assignments) ? args.assignments :
                [args.assignment || {}];
            return Boolean(args.resume_from || args.source_task ||
                assignments.some(item => item && (item.resume_from || item.source_task)));
        }

        function controlActivities(workerName) {
            const activities = [];
            telemetry.tools.forEach((tool, order) => {
                if (tool.actor !== "orchestrator") return;
                let args = {};
                try { args = JSON.parse(tool.arguments || "{}"); } catch (_) { /* Keep malformed telemetry harmless. */ }
                if (!args || typeof args !== "object" || Array.isArray(args)) args = {};
                const activity = { ...tool, args, order };
                activity.targets = controlTargets(activity);
                if (activity.targets.includes(workerName)) activities.push(activity);
            });
            return activities;
        }

        function workerStatusActivities(workerName) {
            const reports = [];
            telemetry.tools.forEach((tool, order) => {
                if (tool.actor !== workerName || tool.name !== "report_progress") return;
                let args = {};
                try { args = JSON.parse(tool.arguments || "{}"); } catch (_) { /* Keep malformed telemetry harmless. */ }
                if (!args || typeof args !== "object" || Array.isArray(args)) args = {};
                reports.push({ ...tool, args, order });
            });
            return reports;
        }

        function activityCategory(activity) {
            if (!activity) return "control";
            if (isCancelActivity(activity)) return "cancel";
            if (isResumeActivity(activity)) return "resume";
            return CONTROL_ACTIONS[activity.name] || "control";
        }

        function isRecentActivity(activity, now) {
            if (!activity.startedAt) return false;
            const elapsed = now - activity.startedAt;
            return elapsed >= 0 && elapsed <= ACTIVITY_ANIMATION_MS;
        }

        function workerToolActivities(workerName) {
            return telemetry.tools.map((tool, order) => ({ ...tool, order }))
                .filter(tool => tool.actor === workerName && tool.name !== "report_progress");
        }

        function isPendingTool(activity) {
            return ["running", "pending"].includes(activity.status);
        }

        function workerEdgeState(workerName) {
            const activities = controlActivities(workerName);
            const reports = workerStatusActivities(workerName);
            const workerTools = workerToolActivities(workerName);
            const events = [...activities, ...reports, ...workerTools]
                .sort((a, b) => a.order - b.order);
            let latest = events[events.length - 1] || null;
            const latestReport = reports[reports.length - 1] || null;
            const reportExamined = Boolean(latestReport && activities.some(activity =>
                activity.name !== "workers_status" && activity.order > latestReport.order));
            const pendingReport = Boolean(latestReport && !reportExamined);
            if (pendingReport && latestReport) latest = latestReport;
            const now = Date.now();
            const category = activityCategory(latest);
            const color = pendingReport ? "yellow" : CONTROL_COLORS[category] || "blue";
            const descriptions = events.map(activity => {
                const action = activity.actor === workerName && activity.name === "report_progress" ?
                    "Worker report" : activity.name.replaceAll("_", " ");
                return `${action} · ${activity.status}`;
            });
            // Pending calls keep flowing until completion. Completed calls use
            // the same five-second lifetime as the existing edge animation.
            const recentTool = events.some(activity => isPendingTool(activity) || isRecentActivity(activity, now));
            return {
                key: `control:${workerName}`,
                kind: "control", color, from: "orchestrator", to: workerName,
                active: recentTool || pendingReport,
                shimmer: recentTool || pendingReport,
                reverse: pendingReport,
                latestActivity: latest,
                events,
                description: pendingReport ?
                    `Pending worker report · ${phaseLabel(agents.get(workerName)?.phase)}` :
                    latest ? `${latest.name.replaceAll("_", " ")} · ${phaseLabel(agents.get(workerName)?.phase)}` :
                    `Control path · ${phaseLabel(agents.get(workerName)?.phase)}`,
                detail: descriptions.length ? descriptions.join("\n") :
                    `${statusLabel(agents.get(workerName)?.status)} · ${agents.get(workerName)?.used || 0}/${agents.get(workerName)?.allocated || 0} rounds`,
                activities, reports, pendingReport
            };
        }

        function scheduleAnimationRefresh() {
            if (finished) return;
            if (animationTimer !== null) clearTimeout(animationTimer);
            animationTimer = null;
            const now = Date.now();
            let delay = null;
            for (const agent of visibleWorkers()) {
                const state = workerEdgeState(agent.name);
                if (!state.active) continue;
                const future = (state.events || state.activities)
                    .filter(activity => activity.startedAt && now - activity.startedAt >= 0 && now - activity.startedAt < ACTIVITY_ANIMATION_MS)
                    .map(activity => ACTIVITY_ANIMATION_MS - (now - activity.startedAt));
                if (future.length) delay = delay === null ? Math.min(...future) : Math.min(delay, ...future);
            }
            if (delay === null) return;
            animationTimer = setTimeout(() => {
                animationTimer = null;
                lastSignature = "";
                // Animation expiry must redraw the current state even when the
                // previous update has already consumed its pending stage.
                if (!pendingStage && lastStage) pendingStage = lastStage;
                schedule();
            }, Math.max(ANIMATION_FRAME_MS, delay + ANIMATION_FRAME_MS));
        }

        function selectConnection(connection) {
            selectedConnectionKey = connection.key;
            selectedEdge = connection;
            inspector.replaceChildren();
            inspector.appendChild(html("span", "swarm-inspector-eyebrow", connection.kind.toUpperCase()));
            inspector.appendChild(html("strong", "swarm-inspector-title",
                `${connection.from} → ${connection.to}`));
            inspector.appendChild(html("p", "swarm-inspector-copy", connection.description));
            if (connection.latestActivity) {
                inspector.appendChild(html("p", "swarm-inspector-latest",
                    `Latest: ${connection.latestActivity.name.replaceAll("_", " ")} · ${connection.latestActivity.status}`));
            }
            if (connection.question && connection.reply) {
                inspector.appendChild(html("p", "swarm-inspector-question",
                    `Question #${connection.question.id}: ${connection.question.text || "No message preview"}`));
                inspector.appendChild(html("p", "swarm-inspector-detail",
                    `Reply #${connection.reply.id}: ${connection.reply.text || "No message preview"}`));
            } else if (connection.events || connection.activities || connection.reports) {
                const events = connection.events || [...(connection.activities || []), ...(connection.reports || [])]
                    .sort((a, b) => a.order - b.order);
                if (events.length) {
                    const list = html("div", "swarm-inspector-operations");
                    events.forEach((activity, index) => {
                        const action = activity.actor === connection.to && activity.name === "report_progress" ?
                            "Worker report" : activity.name.replaceAll("_", " ");
                        const row = html("div", `swarm-inspector-operation${index === events.length - 1 ? " latest" : ""}`,
                            `${action} · ${activity.status}`);
                        list.appendChild(row);
                    });
                    inspector.appendChild(list);
                } else if (connection.detail) {
                    inspector.appendChild(html("p", "swarm-inspector-detail", connection.detail));
                }
            } else if (connection.detail) {
                inspector.appendChild(html("p", "swarm-inspector-detail", connection.detail));
            }
        }

        function makeEdge(connection, from, to, lane = 0) {
            const selected = selectedConnectionKey !== null && connection.key === selectedConnectionKey;
            if (selected) selectedEdge = connection;
            // Orchestrator control paths are always straight. Only peer
            // conversations use curved lanes to avoid the orchestrator node.
            const isPeer = connection.from !== "orchestrator" && connection.to !== "orchestrator";
            const bend = isPeer ? peerEdgeBend(from, to, agents.get("orchestrator"), lane) : 0;
            const control = edgeControl(from, to, bend);
            const points = {
                start: borderPoint(from, control, from),
                end: borderPoint(to, control, to)
            };
            const d = bend === 0 ?
                `M ${points.start.x} ${points.start.y} L ${points.end.x} ${points.end.y}` :
                edgePath(points.start, points.end, bend);
            const path = svg("path", {
                d,
                class: `swarm-edge ${connection.kind}${connection.color ? ` ${connection.color}` : ""}${connection.active ? " active" : ""}${connection.shimmer ? " shimmer" : ""}${connection.reverse ? " reverse" : ""}${selected ? " selected" : ""}`,
                role: "button", tabindex: "0",
                "aria-label": `${connection.from} to ${connection.to}: ${connection.description}`
            });
            const title = svg("title");
            title.textContent = `${connection.from} → ${connection.to}: ${connection.description}`;
            path.appendChild(title);
            const hitPath = svg("path", {
                d, class: "swarm-edge-hit", "aria-hidden": "true", tabindex: "-1"
            });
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
            group.append(path, hitPath);
            if (connection.kind !== "control") {
                const marker = svg("path", {
                    d: "M -7 -4 L 0 0 L -7 4", class: "swarm-edge-arrow", "pointer-events": "none",
                    transform: `translate(${points.end.x} ${points.end.y}) rotate(${Math.atan2(
                        points.end.y - control.y, points.end.x - control.x) * 180 / Math.PI})`
                });
                group.appendChild(marker);
            }
            canvas.querySelector("svg").appendChild(group);
        }

        function drawEdges() {
            const orchestrator = agents.get("orchestrator");
            const messages = currentMessages();
            const byId = new Map(messages.map(message => [message.id, message]));
            const repliesByQuestion = new Map();
            for (const message of messages) {
                if (message.replyTo && byId.has(message.replyTo)) {
                    repliesByQuestion.set(message.replyTo, message);
                }
            }
            const conversations = messages.filter(message => !message.replyTo).map(question => ({
                question,
                reply: repliesByQuestion.get(question.id) || null
            }));

            for (const agent of visibleWorkers()) {
                const state = workerEdgeState(agent.name);
                // Orchestrator/worker conversations share the same single edge.
                // Its inspector retains the question and reply just like peer edges.
                const conversation = conversations.filter(item =>
                    (item.question.from === "orchestrator" && item.question.to === agent.name) ||
                    (item.question.from === agent.name && item.question.to === "orchestrator")
                ).pop();
                if (conversation) {
                    state.question = conversation.question;
                    state.reply = conversation.reply;
                    if (!conversation.reply) state.active = true;
                }
                makeEdge(state, orchestrator, agent);
            }

            const pairLanes = new Map();
            for (const conversation of conversations) {
                const { question, reply } = conversation;
                const from = agents.get(question.from);
                const to = agents.get(question.to);
                if (!from || !to || isCollectedWorker(from) || isCollectedWorker(to)) continue;
                if (question.from === "orchestrator" || question.to === "orchestrator") continue;
                const pairKey = [question.from, question.to].sort().join(":");
                const lane = pairLanes.get(pairKey) || 0;
                pairLanes.set(pairKey, lane + 1);
                const shown = reply || question;
                const isReply = Boolean(reply);
                const kind = isReply ? "reply" : question.delivery === "undelivered" ? "undelivered" : "pending";
                const connection = {
                    key: `conversation:${messageKey(question)}`,
                    kind, from: shown.from, to: shown.to,
                    active: !isReply,
                    description: isReply ? `Reply #${reply.id} to question #${question.id} · ${reply.delivery}` :
                        question.delivery === "undelivered" ? `Undelivered question #${question.id}` :
                        `Question #${question.id} · ${question.delivery}`,
                    question, reply,
                    detail: question.text || "No message preview"
                };
                makeEdge(connection, agents.get(shown.from), agents.get(shown.to), lane);
            }
        }

        function drawNodes() {
            const graph = canvas.querySelector("svg");
            for (const agent of agents.values()) {
                const orchestrator = agent.kind === "orchestrator";
                if (!orchestrator && isCollectedWorker(agent)) continue;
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
                tooltip.textContent = `${agent.name} · ${agent.workerType === "explorer" ? "Explorer (CPU) · " : ""}${phaseLabel(agent.phase)} · ${statusLabel(agent.status)}`;
                group.appendChild(tooltip);
                const name = svg("text", { x: 0, y: -10, class: "swarm-node-name", "text-anchor": "middle" });
                name.textContent = agent.workerType === "explorer" ? agent.name + " · CPU" : agent.name;
                const phase = svg("text", { x: 0, y: 8, class: "swarm-node-phase", "text-anchor": "middle" });
                phase.textContent = short(phaseLabel(agent.phase), 24);
                group.append(name, phase);
                if (!orchestrator) {
                    const progress = svg("text", {
                        x: 0, y: 25, class: "swarm-node-progress", "text-anchor": "middle"
                    });
                    progress.textContent = agent.workerType === "explorer" && agent.budget
                        ? `${agent.budget.tool_calls_used}/${agent.budget.tool_calls_limit} calls · ${agent.budget.report_attempts_used}/${agent.budget.report_attempts_limit} reports`
                        : agent.allocated
                        ? `${agent.used}/${agent.allocated} rounds · ${statusLabel(agent.status)}`
                        : statusLabel(agent.status);
                    group.appendChild(progress);
                }
                graph.appendChild(group);
            }
        }

        function drawGraph() {
            const workers = visibleWorkers();
            const width = Math.max(520, canvas.clientWidth || 520);
            const height = workers.length === 1 ? 280 :
                Math.max(320, Math.min(430, 240 + workers.length * 35));
            layout(width, height);
            if (workers.length === 1) {
                const worker = workers[0];
                worker.x = width * 0.5;
                worker.y = height * 0.24;
                orchestratorPosition(width, height);
            }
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
            const ordered = [...agents.values()].filter(agent => agent.kind === "orchestrator" || !isCollectedWorker(agent)).sort((a, b) => {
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
                progress.append(track, html("span", "", agent.workerType === "explorer" && agent.budget
                    ? `${agent.budget.tool_calls_used}/${agent.budget.tool_calls_limit} calls · ${agent.budget.report_attempts_used}/${agent.budget.report_attempts_limit} reports`
                    : `${agent.used}/${agent.allocated || "–"} rounds`));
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
            lastStage = stage;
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
            const activeCount = visibleWorkers().filter(isActive).length;
            const doneCount = workers.filter(agent => agent.done).length;
            activeMetric.textContent = `${activeCount} active`;
            doneMetric.textContent = `${doneCount}/${workers.length} finished`;
            if (stage.done === true) activeMetric.textContent = "Session finished";

            drawGraph();
            drawStates();
            renderTools();
            scheduleAnimationRefresh();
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
                if (animationTimer !== null) clearTimeout(animationTimer);
                animationTimer = null;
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
                if (animationTimer !== null) clearTimeout(animationTimer);
                animationTimer = null;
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
