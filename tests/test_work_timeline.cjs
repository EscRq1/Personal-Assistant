const assert = require("assert");
class Element {
    constructor(tag) { this.tagName = tag; this.children = []; this.dataset = {}; this._text = ""; }
    append(...children) { for (const c of children) { c.parentNode = this; this.children.push(c); } }
    appendChild(c) { this.append(c); }
    get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
    set textContent(value) { this._text = String(value); this.children = []; }
    all(cls) { return this.children.flatMap(c => (c.className === cls ? [c] : []).concat(c.all(cls))); }
}
global.document = {createElement: tag => new Element(tag)};
const {create, elapsed} = require("../electron-gui/src/javascript/work-timeline.js");
const parent = new Element("main");
const t = create(parent);
const s1 = {task_id:"a",stage_id:"explore",stage_title:"Inspect files"};
const n1 = {...s1,node_id:"file",node_title:"Inspect backend",attempt:1};
t.update({kind:"round", ...n1});
t.update({kind:"call", ...n1, call_id:"1",tool:"sandbox_exec",label:"Read files",status:"requested"});
t.update({kind:"call", ...n1, call_id:"1",tool:"sandbox_exec",label:"Read files",status:"succeeded",elapsed:2});
t.append("Found entry point.");
assert.equal(parent.all("work-stage").length,1);
assert.equal(parent.all("work-node").length,1);
assert.equal(parent.all("work-call").length,1);
assert(parent.all("work-call")[0].textContent.includes("succeeded"));
assert(parent.all("work-commentary")[0].textContent.includes("Found entry point"));
assert.equal(parent.all("work-call")[0].dataset.taskControl, "false");
t.update({kind:"call", ...n1, call_id:"2",tool:"marked_current_stage_done", label:"Inspected",status:"requested",task_control:true});
t.update({kind:"call", ...n1, call_id:"2",tool:"marked_current_stage_done", label:"Inspected",status:"returned",task_control:true});
assert.equal(parent.all("work-call")[1].dataset.taskControl, "true");
assert.equal(parent.all("work-call")[1].dataset.status, "returned");
t.update({kind:"call", ...n1, call_id:"3",tool:"retry_node",status:"failed",task_control:true});
assert.equal(parent.all("work-call")[2].dataset.taskControl, "true");
assert.equal(parent.all("work-call")[2].dataset.status, "failed");
t.update({kind:"round",task_id:"a", stage_id:"delivery", stage_title:"Deliver",
    stages:[{id:"explore",status:"done"}],nodes:[{id:"file",status:"completed",attempts:1}]});
assert.equal(parent.all("work-stage").length,2);
assert.equal(parent.all("work-node").length,1);
assert(parent.all("work-state").some(x => x.textContent === "done" && x.dataset.status === "done"));
assert(parent.all("work-state").some(x => x.dataset.status === "completed"));
t.hide();
assert(parent.children[0].hidden);
t.show();
assert(!parent.children[0].hidden);
assert.equal(elapsed(61000),"1m 1s");
t.finish();
console.log("Work timeline UI smoke tests passed");
