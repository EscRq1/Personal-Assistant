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
const context = {
    window: {}, document, console,
    requestAnimationFrame(callback) { const id = nextFrame++; frames.set(id, callback); return id; },
    cancelAnimationFrame(id) { frames.delete(id); }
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

// A reply replaces the question edge, and its inspector retains both messages.
graph.update(stage("generating", 4));
flush();
assert.strictEqual(root.queryAll(".pending").filter(node => node.classList.contains("swarm-edge")).length, 0,
    "answered question edge is removed");
const replyEdge = root.queryAll(".reply").find(node => node.classList.contains("swarm-edge"));
assert(replyEdge, "answered conversation has one reply edge");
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
          arguments: '{"task_id":"agent1"}', status: "completed" },
        { key: "orchestrator:collect", id: "collect", actor: "orchestrator", name: "collect_worker",
          arguments: '{"task_id":"agent2","action":"integrate"}', status: "completed" },
        { key: "orchestrator:resume", id: "resume", actor: "orchestrator", name: "delegate_worker",
          arguments: '{"worker_id":"worker1","assignment":{"task":"Continue","iterations":2,"resume_from":{"batch_id":"0123456789abcdef0123456789abcdef","agent_id":"agent1"}}}',
          result: '{"accepted":[{"task_id":"agent3","worker_id":"worker1"}]}', status: "running" },
        { key: "orchestrator:cancel", id: "cancel", actor: "orchestrator", name: "interrupt_worker",
          arguments: '{"task_id":"agent2","reason":"Stop"}', status: "completed" },
        { key: "agent1:progress", id: "progress", actor: "agent1", name: "report_progress",
          arguments: '{"summary":"Blocked on parser"}', status: "completed" }
    ],
    messages: []
};
graph.update(stage("generating", 6, {}, actionTelemetry));
flush();
assert(root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("blue")),
    "inspection and collection edges are blue");
assert(root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("green")),
    "resume edges are green");
assert(root.queryAll(".control").some(node => node.classList.contains("swarm-edge") && node.classList.contains("red")),
    "cancellation edges are red");
assert.strictEqual(root.queryAll(".status").filter(node => node.classList.contains("swarm-edge") && node.classList.contains("yellow")).length, 1,
    "worker status report gets a yellow edge");

// Three workers expose the bottom-pair case where an inward arc crosses the orchestrator.
const threeWorkerTelemetry = {
    tools: telemetry.tools,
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

const tabs = root.queryAll(".swarm-dashboard-tab");
tabs.find(tab => tab.dataset.tab === "states").click();
assert.strictEqual(root.query(".swarm-panel-graph").hidden, true, "graph tab hides");
assert.strictEqual(root.query(".swarm-panel-states").hidden, false, "states tab opens");
assert(root.queryAll(".swarm-agent-card").length >= 3, "active state cards rendered");
assert(root.queryAll(".swarm-phase-step").length >= 2, "phase history rendered");

tabs.find(tab => tab.dataset.tab === "tools").click();
assert.strictEqual(root.query(".swarm-panel-tools").hidden, false, "tools tab opens");
assert.strictEqual(root.queryAll(".swarm-tool-item").length, 2, "tool history rendered");
assert.strictEqual(filterValue(root), "all", "default tool filter has an explicit value");
assert(root.textContent.includes("sandbox_exec"), "worker tool name rendered");
assert(root.textContent.includes("delegate_worker"), "orchestrator tool name rendered");
const filter = root.query(".swarm-tool-filter");
filter.value = "agent1";
filter.listeners.change.forEach(callback => callback());
assert.strictEqual(root.queryAll(".swarm-tool-item").length, 1, "agent filter limits tool history");
assert(!root.textContent.includes("delegate_worker"), "other agent tools hidden by filter");

const toggle = root.query(".swarm-dashboard-toggle");
toggle.click();
assert.strictEqual(root.query(".swarm-dashboard-body").hidden, true, "toggle collapses dashboard");
toggle.click();
assert.strictEqual(root.query(".swarm-dashboard-body").hidden, false, "toggle expands dashboard");

graph.update({ agents: { agent1: null, agent2: [] }, status: "failed", telemetry: null });
flush();
assert.strictEqual(root.queryAll(".swarm-node").length, 1, "malformed agents ignored safely");
assert.strictEqual(root.queryAll(".swarm-tool-item").length, 1, "malformed telemetry preserves last valid history and filter");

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
