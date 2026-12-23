const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

class ClassList {
    constructor(node) { this.node = node; this.values = new Set(); }
    add(...names) { names.forEach(name => this.values.add(name)); this.sync(); }
    remove(...names) { names.forEach(name => this.values.delete(name)); this.sync(); }
    toggle(name, force) {
        const enabled = force === undefined ? !this.values.has(name) : Boolean(force);
        enabled ? this.values.add(name) : this.values.delete(name);
        this.sync();
        return enabled;
    }
    contains(name) { return this.values.has(name); }
    sync() { this.node._className = [...this.values].join(" "); }
    set(value) { this.values = new Set(String(value).split(/\s+/).filter(Boolean)); this.sync(); }
}
class TestNode {
    constructor(tag) {
        this.tagName = tag; this.children = []; this.parentNode = null;
        this.attributes = {}; this.dataset = {}; this.style = { setProperty() {} };
        this.classList = new ClassList(this); this._className = ""; this._textContent = "";
        this.hidden = false; this.isConnected = true; this.clientWidth = 700;
        this.listeners = {}; this.value = ""; this.tabIndex = 0;
    }
    set className(value) { this.classList.set(value); }
    get className() { return this._className; }
    set textContent(value) { this._textContent = String(value); this.children = []; }
    get textContent() { return this._textContent + this.children.map(child => child.textContent).join(""); }
    setAttribute(key, value) { this.attributes[key] = String(value); if (key === "class") this.className = value; }
    getAttribute(key) { return this.attributes[key]; }
    removeAttribute(key) { delete this.attributes[key]; }
    append(...nodes) {
        nodes.forEach(node => {
            if (typeof node === "string") node = new TestNode("#text");
            node.parentNode = this; this.children.push(node);
        });
    }
    appendChild(node) { this.append(node); return node; }
    insertBefore(node, before) {
        node.parentNode = this;
        const index = this.children.indexOf(before);
        this.children.splice(index < 0 ? this.children.length : index, 0, node);
        return node;
    }
    replaceChildren(...nodes) { this.children = []; this._textContent = ""; this.append(...nodes); }
    addEventListener(type, callback) { (this.listeners[type] ||= []).push(callback); }
    click() { (this.listeners.click || []).forEach(callback => callback({ target: this })); }
    remove() { this.isConnected = false; if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(child => child !== this); }
    descendants() {
        const result = [];
        const walk = node => { for (const child of node.children) { result.push(child); walk(child); } };
        walk(this); return result;
    }
    queryAll(selector) {
        return this.descendants().filter(node => selector.startsWith(".")
            ? node.classList.contains(selector.slice(1)) : node.tagName === selector);
    }
    query(selector) { return this.queryAll(selector)[0] || null; }
    querySelector(selector) { return this.query(selector); }
}
const document = {
    createElement: tag => new TestNode(tag),
    createElementNS: (namespace, tag) => new TestNode(tag),
    createTextNode: value => { const node = new TestNode("#text"); node.textContent = value; return node; }
};
let nextFrame = 1;
const frames = new Map();
let nextTimer = 1;
const timers = new Map();
let clockOffset = 0;
const RealDate = Date;
class TestDate extends RealDate {
    constructor(...args) { super(...(args.length ? args : [RealDate.now() + clockOffset])); }
    static now() { return RealDate.now() + clockOffset; }
}
const context = {
    window: {}, document, console, Date: TestDate,
    requestAnimationFrame(callback) { const id = nextFrame++; frames.set(id, callback); return id; },
    cancelAnimationFrame(id) { frames.delete(id); },
    setTimeout(callback, delay) { const id = nextTimer++; timers.set(id, { callback, delay }); return id; },
    clearTimeout(id) { timers.delete(id); }
};
vm.createContext(context);
vm.runInContext(fs.readFileSync("electron-gui/src/javascript/swarm-graph.js", "utf8"), context);
function filterValue(root) {
    const select = root.query(".swarm-tool-filter");
    return select.children.find(option => option.value === select.value)?.value || "";
}
const parent = new TestNode("div");
const graph = context.window.SwarmGraph.create(parent);
const root = graph.element;
assert(root.hidden, "dashboard starts hidden");
const flush = () => { const pending = [...frames.values()]; frames.clear(); pending.forEach(callback => callback()); };
const telemetry = {
    revision: 4,
    tools: [
        { key: "agent1:call-1", id: "call-1", actor: "agent1", name: "sandbox_exec", arguments: '{"command":"pwd"}', result: '{"exit_code":0}', status: "completed", duration_ms: 12.5 },
        { key: "orchestrator:control-1", id: "control-1", actor: "orchestrator", name: "delegate_worker", arguments: '{"assignment":{}}', status: "running" }
    ],
    messages: [
        { id: 1, from: "agent1", to: "agent2", text: "Can you inspect the parser?", delivery: "presented" },
        { id: 2, from: "agent2", to: "agent1", text: "Checking now", delivery: "queued", reply_to: 1 }
    ]
};
const stage = (phase, used, extra = {}, extraTelemetry = telemetry) => ({
    tool: "workers_status", batch_id: "batch-1234", status: "running", done: false,
    agents: {
        orchestrator: { phase: "orchestrating", status: "running", done: false, iterations_used: 1, iterations_allocated: 8 },
        agent1: { phase, status: "running", done: false, iterations_used: used, iterations_allocated: 8 },
        agent2: { phase: "queued", status: "running", done: false, iterations_used: 0, iterations_allocated: 4 },
        ...extra
    }, telemetry: extraTelemetry
});

graph.update(stage("generating", 2));
flush();
assert(!root.hidden, "dashboard appears after first update");
assert.strictEqual(root.query(".swarm-dashboard-body").hidden, false, "first update expands dashboard");
assert.strictEqual(root.queryAll(".swarm-node").length, 3, "orchestrator and workers rendered");
assert.strictEqual(root.queryAll(".control").filter(node => node.classList.contains("swarm-edge")).length, 2, "one control edge per worker");
assert.strictEqual(root.queryAll(".reply").filter(node => node.classList.contains("swarm-edge")).length, 1, "real reply gets directed edge");
assert(root.textContent.includes("2/8 rounds"), "iteration progress rendered");
assert(root.textContent.includes("Model working"), "phase label rendered");
assert.strictEqual(root.query(".swarm-panel-graph").hidden, false, "graph tab selected initially");
assert.strictEqual(root.query(".swarm-panel-states").hidden, true, "states tab initially hidden");

// A pending question has its own directed, selectable edge and inspector data.
const pendingTelemetry = { tools: telemetry.tools, messages: [telemetry.messages[0]] };
graph.update(stage("sandbox_exec", 3, {}, pendingTelemetry));
flush();
assert.strictEqual(root.queryAll(".pending").filter(node => node.classList.contains("swarm-edge")).length, 1, "unanswered question gets pending edge");
assert.strictEqual(root.queryAll(".swarm-edge-label").length, 0, "edge text labels are removed");
const pendingEdge = root.queryAll(".pending").find(node => node.classList.contains("swarm-edge"));
assert(pendingEdge.getAttribute("aria-label").includes("Question #1"), "pending edge remains accessible without a label");
pendingEdge.click();
assert(root.query(".swarm-edge-inspector").textContent.includes("agent1 → agent2"), "edge inspector shows endpoints");
assert(root.query(".swarm-edge-inspector").textContent.includes("Can you inspect the parser?"), "edge inspector shows real preview");
assert(pendingEdge.classList.contains("active"), "unanswered question edge animates");

// A reply replaces the question edge, and its inspector retains both messages.
graph.update(stage("generating", 4));
flush();
assert.strictEqual(root.queryAll(".pending").filter(node => node.classList.contains("swarm-edge")).length, 0,
    "answered question edge is removed");
const replyEdge = root.queryAll(".reply").find(node => node.classList.contains("swarm-edge"));
assert(replyEdge, "answered conversation has one reply edge");
assert(!replyEdge.classList.contains("active"), "reply edge does not animate");
replyEdge.click();
const replyInspector = root.query(".swarm-edge-inspector").textContent;
assert(replyInspector.includes("Can you inspect the parser?"), "reply inspector includes initial question");
assert(replyInspector.includes("Checking now"), "reply inspector includes worker reply");
assert(replyInspector.includes("Question #1") && replyInspector.includes("Reply #2"),
    "reply inspector identifies both messages");

// Simultaneous questions between the same workers get separate curved lanes.
const simultaneousTelemetry = {
    tools: telemetry.tools,
    messages: [
        { id: 10, from: "agent1", to: "agent2", text: "First question", delivery: "presented" },
        { id: 11, from: "agent1", to: "agent2", text: "Simultaneous question", delivery: "queued" }
    ]
};
graph.update(stage("generating", 5, {}, simultaneousTelemetry));
flush();
const simultaneousEdges = root.queryAll(".pending").filter(node => node.classList.contains("swarm-edge"));
assert.strictEqual(simultaneousEdges.length, 2, "simultaneous questions have separate edges");
assert.notStrictEqual(simultaneousEdges[0].getAttribute("d"), simultaneousEdges[1].getAttribute("d"),
    "simultaneous questions use different paths");
simultaneousEdges[1].click();
assert(root.query(".swarm-edge-inspector").textContent.includes("Simultaneous question"),
    "each nearby question edge opens its own question");

// Orchestrator actions have action-specific colors and worker reports are yellow.
const actionTelemetry = {
    tools: [
        { key: "orchestrator:inspect", id: "inspect", actor: "orchestrator", name: "inspect_worker",
          arguments: '{"task_id":"agent1"}', status: "completed", started_at: Date.now() - 6000 },
        { key: "orchestrator:collect", id: "collect", actor: "orchestrator", name: "collect_worker",
          arguments: '{"task_id":"agent2","action":"integrate"}', status: "completed", started_at: Date.now() - 6000 },
        { key: "orchestrator:resume", id: "resume", actor: "orchestrator", name: "delegate_worker",
          arguments: '{"worker_id":"worker1","assignment":{"task":"Continue","iterations":2,"resume_from":{"batch_id":"0123456789abcdef0123456789abcdef","agent_id":"agent1"}}}',
          result: '{"accepted":[{"task_id":"agent2","worker_id":"worker1"}]}', status: "running", started_at: Date.now() },
        { key: "orchestrator:cancel", id: "cancel", actor: "orchestrator", name: "interrupt_worker",
          arguments: '{"task_id":"agent2","reason":"Stop"}', status: "completed", started_at: Date.now() - 6000 },
        { key: "agent1:progress", id: "progress", actor: "agent1", name: "report_progress",
          arguments: '{"summary":"Blocked on parser"}', status: "completed", started_at: Date.now() }
    ],
    messages: []
};
graph.update(stage("generating", 6, {}, actionTelemetry));
flush();
const workerControls = root.queryAll(".control").filter(node => node.classList.contains("swarm-edge"));
assert.strictEqual(workerControls.length, 2, "all actions share one edge per worker");
assert(workerControls.some(node => node.classList.contains("yellow") && node.classList.contains("active")),
    "unexamined worker report uses yellow and animates on the shared edge");
assert.strictEqual(root.queryAll(".status").filter(node => node.classList.contains("swarm-edge")).length, 0,
    "worker reports do not create additional edges");
for (const edge of workerControls) {
    assert(/^M [-\d.]+ [-\d.]+ L [-\d.]+ [-\d.]+$/.test(edge.getAttribute("d")),
        `orchestrator edge is straight: ${edge.getAttribute("d")}`);
}
workerControls.find(node => node.classList.contains("yellow")).click();
assert(root.query(".swarm-edge-inspector").textContent.includes("Worker report"),
    "shared edge inspector retains worker report history");

// A later examination stops the yellow report animation without adding an edge.
const examinedTelemetry = {
    tools: [
        actionTelemetry.tools.filter(tool => tool.name === "report_progress"),
        { key: "orchestrator:examine", id: "examine", actor: "orchestrator", name: "inspect_worker",
          arguments: '{"task_id":"agent1"}', status: "completed", started_at: Date.now() - 6000 }
    ],
    messages: []
};
graph.update(stage("generating", 7, {}, examinedTelemetry));
flush();
const examinedControls = root.queryAll(".control").filter(node => node.classList.contains("swarm-edge"));
assert.strictEqual(examinedControls.length, 2, "examination still uses the existing shared edges");
assert(examinedControls.some(node => node.classList.contains("blue") && !node.classList.contains("active")),
    "inspection is blue and a six-second-old call is no longer animated");
assert(!examinedControls.some(node => node.classList.contains("yellow")),
    "examined report no longer forces yellow animation state");

const resumeTelemetry = { tools: [actionTelemetry.tools.find(tool => tool.name === "delegate_worker")], messages: [] };
graph.update(stage("generating", 9, {}, resumeTelemetry));
flush();
assert(root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("green") && node.classList.contains("active")),
    "recent resume uses green and animates on the shared edge");
const resumeTimer = [...timers.values()][0];
assert(resumeTimer && resumeTimer.delay > 0 && resumeTimer.delay <= 5016,
    "recent tool animation schedules its five-second expiry");
timers.clear();
clockOffset = resumeTimer.delay;
resumeTimer.callback();
flush();
assert(root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("active")),
    "running tool call keeps animating until it completes");
const finishedResumeTelemetry = { tools: [{ ...actionTelemetry.tools.find(tool => tool.name === "delegate_worker"), status: "completed" }], messages: [] };
graph.update(stage("generating", 9, {}, finishedResumeTelemetry));
flush();
assert(!root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("active")),
    "completed tool animation stops after five seconds");

// Cancellation has its own color on the same straight edge.
const cancelTelemetry = { tools: [actionTelemetry.tools.find(tool => tool.name === "interrupt_worker")], messages: [] };
graph.update(stage("generating", 8, {}, cancelTelemetry));
flush();
assert(root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("red")),
    "cancellation is red on the shared edge");

// Three workers expose the bottom-pair case where an inward arc crosses the orchestrator.
const threeWorkerTelemetry = {
    tools: [],
    messages: [
        { id: 3, from: "agent1", to: "agent2", text: "Top to bottom right", delivery: "presented" },
        { id: 4, from: "agent2", to: "agent3", text: "Bottom pair", delivery: "presented" },
        { id: 5, from: "agent3", to: "agent1", text: "Bottom left to top", delivery: "presented" }
    ]
};
const threeWorkerStage = {
    batch_id: "batch-three-workers", status: "running", done: false,
    agents: {
        orchestrator: { phase: "orchestrating", status: "running", done: false, iterations_used: 1, iterations_allocated: 8 },
        agent1: { phase: "generating", status: "running", done: false, iterations_used: 2, iterations_allocated: 8 },
        agent2: { phase: "generating", status: "running", done: false, iterations_used: 3, iterations_allocated: 8 },
        agent3: { phase: "generating", status: "running", done: false, iterations_used: 4, iterations_allocated: 8 }
    }, telemetry: threeWorkerTelemetry
};
graph.update(threeWorkerStage);
flush();
const orchestratorNode = root.queryAll(".swarm-node").find(node => node.classList.contains("orchestrator"));
const orchestratorTransform = orchestratorNode.getAttribute("transform").match(/translate\(([-\d.]+) ([-\d.]+)\)/);
const orchestratorBox = orchestratorNode.query("rect").attributes;
const clearance = {
    left: Number(orchestratorTransform[1]) + Number(orchestratorBox.x) - 5,
    right: Number(orchestratorTransform[1]) + Number(orchestratorBox.x) + Number(orchestratorBox.width) + 5,
    top: Number(orchestratorTransform[2]) + Number(orchestratorBox.y) - 5,
    bottom: Number(orchestratorTransform[2]) + Number(orchestratorBox.y) + Number(orchestratorBox.height) + 5
};
const peerEdges = root.queryAll(".swarm-edge").filter(node => !node.classList.contains("control"));
assert.strictEqual(peerEdges.length, 3, "three-worker messages render direct peer edges");
for (const edge of peerEdges) {
    const match = edge.getAttribute("d").match(/^M ([-\d.]+) ([-\d.]+) Q ([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)$/);
    assert(match, `peer edge has a quadratic path: ${edge.getAttribute("d")}`);
    const [startX, startY, controlX, controlY, endX, endY] = match.slice(1).map(Number);
    for (let step = 0; step <= 500; step += 1) {
        const t = step / 500;
        const u = 1 - t;
        const x = u * u * startX + 2 * u * t * controlX + t * t * endX;
        const y = u * u * startY + 2 * u * t * controlY + t * t * endY;
        assert(!(x > clearance.left && x < clearance.right && y > clearance.top && y < clearance.bottom),
            `${edge.getAttribute("aria-label")} crosses the orchestrator at (${x}, ${y})`);
    }
}
assert.strictEqual(root.queryAll(".control").filter(node => node.classList.contains("swarm-edge")).length, 3,
    "three-worker control edges remain present");
for (const edge of root.queryAll(".control").filter(node => node.classList.contains("swarm-edge"))) {
    assert(!edge.getAttribute("d").includes(" Q "), "single-worker and multi-worker control paths are straight");
}

const tabs = root.queryAll(".swarm-dashboard-tab");
tabs.find(tab => tab.dataset.tab === "states").click();
assert.strictEqual(root.query(".swarm-panel-graph").hidden, true, "graph tab hides");
assert.strictEqual(root.query(".swarm-panel-states").hidden, false, "states tab opens");
assert(root.queryAll(".swarm-agent-card").length >= 3, "active state cards rendered");
assert(root.queryAll(".swarm-phase-step").length >= 2, "phase history rendered");

tabs.find(tab => tab.dataset.tab === "tools").click();
assert.strictEqual(root.query(".swarm-panel-tools").hidden, false, "tools tab opens");
assert.strictEqual(root.queryAll(".swarm-tool-item").length, 0, "tool history rendered");
assert.strictEqual(filterValue(root), "all", "default tool filter has an explicit value");
assert(!root.textContent.includes("sandbox_exec"), "empty telemetry renders no worker tool");
assert(!root.textContent.includes("delegate_worker"), "empty telemetry renders no orchestrator tool");
const filter = root.query(".swarm-tool-filter");
filter.value = "agent1";
filter.listeners.change.forEach(callback => callback());
assert.strictEqual(root.queryAll(".swarm-tool-item").length, 0, "agent filter limits empty tool history");

const toggle = root.query(".swarm-dashboard-toggle");
toggle.click();
assert.strictEqual(root.query(".swarm-dashboard-body").hidden, true, "toggle collapses dashboard");
toggle.click();
assert.strictEqual(root.query(".swarm-dashboard-body").hidden, false, "toggle expands dashboard");

graph.update({ agents: { agent1: null, agent2: [] }, status: "failed", telemetry: null });
flush();
assert.strictEqual(root.queryAll(".swarm-node").length, 1, "malformed agents ignored safely");
assert.strictEqual(root.queryAll(".swarm-tool-item").length, 0, "malformed telemetry preserves last valid history and filter");

graph.update({
    batch_id: "batch-single", status: "running", done: false,
    agents: {
        orchestrator: { phase: "orchestrating", status: "running", done: false },
        agent1: { phase: "generating", status: "running", done: false }
    }, telemetry: { tools: [], messages: [] }
});
flush();
const singleEdges = root.queryAll(".control").filter(node => node.classList.contains("swarm-edge"));
assert.strictEqual(singleEdges.length, 1, "single worker has exactly one orchestrator edge");
const singleMatch = singleEdges[0].getAttribute("d").match(/^M ([-\d.]+) ([-\d.]+) L ([-\d.]+) ([-\d.]+)$/);
assert(singleMatch, "single worker edge is a straight line");
const singleLength = Math.hypot(Number(singleMatch[3]) - Number(singleMatch[1]), Number(singleMatch[4]) - Number(singleMatch[2]));
assert(singleLength > 30, `single worker edge has a visible connection length: ${singleLength}`);

// Collected workers are removed from the graph and its control edges.
const collectedStage = {
    batch_id: "batch-collected", status: "running", done: false,
    agents: {
        orchestrator: { phase: "orchestrating", status: "running", done: false },
        agent1: { phase: "completed", status: "completed", done: true, disposition: { action: "integrate" } },
        agent2: { phase: "generating", status: "running", done: false }
    }, telemetry: { tools: [], messages: [] }
};
graph.update(collectedStage);
flush();
assert.strictEqual(root.queryAll(".swarm-node").length, 2, "collected worker box is discarded");
assert.strictEqual(root.queryAll(".control").filter(node => node.classList.contains("swarm-edge")).length, 1,
    "collected worker control edge is discarded");
assert(!root.queryAll(".swarm-node").some(node => node.textContent.includes("agent1")),
    "collected worker is absent from rendered nodes");

// A successful collect tool also removes a worker when no disposition is in the agent snapshot.
const collectionTelemetry = { tools: [{
    key: "orchestrator:collect-new", id: "collect-new", actor: "orchestrator", name: "collect_worker",
    arguments: '{"task_id":"agent2","action":"reference"}', result: '{"reviewed":true,"task_id":"agent2"}',
    status: "completed", started_at: Date.now() - 6000
}], messages: [] };
graph.update({
    ...collectedStage,
    agents: {
        ...collectedStage.agents,
        agent1: { phase: "generating", status: "running", done: false },
        agent2: { phase: "completed", status: "completed", done: true }
    }, telemetry: collectionTelemetry
});
flush();
assert.strictEqual(root.queryAll(".swarm-node").length, 2, "successful collect result removes its worker");
assert(!root.queryAll(".swarm-node").some(node => node.textContent.includes("agent2")),
    "collected worker identified by telemetry is absent");

// Worker reports flow back toward the orchestrator and shimmer with the edge.
const reportTelemetry = { tools: [{
    key: "agent1:report-new", id: "report-new", actor: "agent1", name: "report_progress",
    arguments: '{"summary":"Need review"}', status: "completed", started_at: context.Date.now()
}], messages: [] };
graph.update({
    ...collectedStage,
    agents: {
        ...collectedStage.agents,
        agent1: { phase: "generating", status: "running", done: false },
        agent2: { phase: "generating", status: "running", done: false }
    }, telemetry: reportTelemetry
});
flush();
const reportEdge = root.queryAll(".control").find(node => node.classList.contains("swarm-edge") && node.classList.contains("yellow"));
assert(reportEdge && reportEdge.classList.contains("reverse"), "report animation flows worker to orchestrator");
assert(reportEdge.classList.contains("shimmer"), "report edge shimmers while pending examination");
reportEdge.click();
assert(root.query(".swarm-inspector-latest").textContent.includes("report progress"),
    "inspector identifies the latest operation");
assert(root.queryAll(".swarm-inspector-operation").some(node => node.classList.contains("latest") && node.textContent.includes("Worker report")),
    "latest operation is bold or underlined in the inspector");

// Recent worker tool calls use the same shimmer lifetime as the edge animation.
const recentToolTelemetry = { tools: [{
    key: "agent1:tool-new", id: "tool-new", actor: "agent1", name: "sandbox_exec",
    arguments: '{"command":"pwd"}', status: "completed", started_at: context.Date.now()
}], messages: [] };
graph.update({
    ...collectedStage,
    agents: {
        ...collectedStage.agents,
        agent1: { phase: "generating", status: "running", done: false },
        agent2: { phase: "generating", status: "running", done: false }
    }, telemetry: recentToolTelemetry
});
flush();
const recentToolEdge = root.queryAll(".control").find(node => node.classList.contains("swarm-edge") && node.classList.contains("shimmer") && !node.classList.contains("reverse"));
assert(recentToolEdge, "recent tool call shimmers without reversing flow");
const shimmerTimer = [...timers.values()].find(timer => timer.delay > 0 && timer.delay <= 5016);
assert(shimmerTimer, "shimmer expiry is scheduled");
timers.clear();
clockOffset += shimmerTimer.delay + 16;
shimmerTimer.callback();
flush();
assert(!root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("shimmer")),
    "shimmer ends with the five-second edge animation");

graph.update({
    batch_id: "batch-1234", status: "completed", done: true,
    agents: {
        orchestrator: { phase: "completed", status: "completed", done: true },
        agent1: { phase: "completed", status: "completed", done: true, iterations_used: 4, iterations_allocated: 8 }
    }, telemetry: { tools: [], messages: [] }
});
graph.finish();
assert(root.classList.contains("is-finished"), "finish marks dashboard complete");
assert(root.textContent.includes("1/1 finished"), "final summary rendered");
graph.destroy();
assert(!root.isConnected, "destroy removes dashboard");
console.log("Swarm dashboard UI smoke tests passed");
