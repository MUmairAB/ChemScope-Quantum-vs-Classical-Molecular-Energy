// Check the pages with a small stand-in for the browser document.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import * as app from "../../app/src/pages.js";
import * as workflow from "../../app/src/workflow.js";
import * as evidence from "../../app/src/evidence.js";
import { studyData as data } from "./study_data.js";

const appFolder = new URL("../../app/", import.meta.url);
const initial = () => workflow.initialState(data);
const allStates = data.choices.replicates.flatMap(replicate => data.choices.caps.flatMap(cap => data.choices.draws.map(draws => ({ ...initial(), replicate, cap, draws }))));
const controls = fs.readFileSync(new URL("index.html", appFolder), "utf8");
const stylesheet = fs.readFileSync(new URL("main.css", appFolder), "utf8");

for (const state of allStates) {
  test(`saved filters: replicate ${state.replicate}, cap ${state.cap}, draws ${state.draws}`, () => {
    const { setting } = workflow.selection(data, state);
    for (const geometry of setting.geometries) {
      const selected = { ...state, geometry: geometry.instance_id };
      for (let stage = 0; stage < 6; stage++) {
        const page = app.renderPage(data, { ...selected, stage });
        assert.match(page["persistent-status"], /H₆ improvement gate: not applied/);
        assert.match(page["persistent-status"], /H₄ correctness gate: passed/);
        assert.match(page["stage-footer"], /1,103 planned · 1,101 completed · 2 failed/);
        assert.doesNotMatch(Object.values(page).join(""), /undefined|NaN/);
      }
      const chart = app.errorChart(data, selected);
      const table = app.methodTable(data, selected);
      for (const group of geometry.groups) {
        assert.ok(chart.includes(group.display.error_short), group.method);
        assert.ok(table.includes(evidence.escapeHtml(group.display.error)), group.method);
        assert.ok(table.includes(evidence.escapeHtml(group.display.dimension)), group.method);
        assert.ok(table.includes(evidence.escapeHtml(group.display.rows)), group.method);
      }
      if (state.cap === 8 && geometry.spacing_angstrom === 2.2) {
        assert.match(chart, /partial 19\/20/);
        assert.match(table, /partial: 19 of 20 rows/);
        for (const kind of ["uniform_minus_circuit", "cisd_minus_circuit"]) {
          const comparison = app.comparison(data, selected, kind);
          assert.match(comparison, /Comparison incomplete/);
          assert.doesNotMatch(comparison, /Saved paired interval/);
        }
      } else {
        for (const kind of ["uniform_minus_circuit", "cisd_minus_circuit"]) {
          const saved = geometry.comparison[kind];
          const comparison = app.comparison(data, selected, kind);
          assert.ok(comparison.includes(saved.display.value));
          assert.ok(comparison.includes(saved.display.interval));
          assert.ok(comparison.includes(saved.percentiles.map(value => Number(value.toFixed(2))).join("–")));
        }
      }
    }
    const original = evidence.renderAll(data, state);
    const direct = app.renderPage(data, { ...state, mode: "evidence" });
    for (const key of ["accuracy-chart", "accuracy-table", "comparison-table", "cost-table", "sensitivity-body", "failure-body"]) {
      assert.ok(direct["stage-content"].includes(original[key]), `${key} must remain available`);
    }
    for (const key of ["provenance-inputs", "provenance-report", "provenance-runs", "provenance-execution"]) {
      assert.ok(direct["provenance-panel"].includes(original[key]), key);
    }
  });
}

test("navigation retains saved choices, supports completed stages, and resets explicitly", () => {
  let state = initial();
  for (const [name, value] of Object.entries({ replicate: 2, cap: 8, draws: 512, geometry: "h6-r2200", method: "uniform_valid" })) {
    state = workflow.transition(data, state, { type: "select", name, value });
  }
  assert.equal(workflow.transition(data, state, { type: "stage", value: 5 }).stage, 0);
  for (let stage = 1; stage <= 5; stage++) {
    state = workflow.transition(data, state, { type: "next" });
    assert.equal(state.stage, stage);
    assert.equal(state.geometry, "h6-r2200");
    assert.equal(state.method, "uniform_valid");
    assert.equal(state.cap, 8);
    assert.equal(state.draws, 512);
    assert.equal(state.replicate, 2);
  }
  assert.equal(workflow.transition(data, state, { type: "next" }).stage, 5);
  state = workflow.transition(data, state, { type: "stage", value: 2 });
  assert.equal(state.stage, 2);
  state = workflow.transition(data, state, { type: "back" });
  assert.equal(state.stage, 1);
  state = workflow.transition(data, state, { type: "mode", value: "evidence" });
  assert.equal(state.cap, 8);
  assert.equal(state.mode, "evidence");
  assert.deepEqual(workflow.transition(data, state, { type: "reset" }), initial());
});

test("non-archive choices cannot become selected values", () => {
  for (const [name, value] of [["draws", 1000], ["cap", 7], ["replicate", 4], ["geometry", "h6-r1500"], ["method", "hardware"], ["failure", 2]]) {
    assert.throws(() => workflow.transition(data, initial(), { type: "select", name, value }), /Only saved choices/);
  }
});

test("source selection drives exact schematic size and equivalent table emphasis", () => {
  for (const state of allStates) {
    const { setting } = workflow.selection(data, state);
    for (const geometry of setting.geometries) for (const group of geometry.groups) {
      const selected = { ...state, geometry: geometry.instance_id, method: group.method };
      const map = app.configurationMap(data, selected);
      assert.equal((map.match(/class="map-cell /g) || []).length, 400);
      assert.equal((map.match(/class="map-cell selected"/g) || []).length, group.dimension_range[0]);
      assert.equal((map.match(/class="map-cell (?:selected|possible)"/g) || []).length, group.dimension_range[1]);
      assert.match(map, /Not saved configuration identities/);
      assert.ok(map.includes(group.display.dimension));
      assert.match(app.methodTable(data, selected), /row-selected/);
    }
  }
});

test("molecule has six atoms and changes only to the selected saved spacing", () => {
  const molecule = app.molecule(2.2, true);
  assert.equal((molecule.match(/class="atom"/g) || []).length, 6);
  assert.match(molecule, /r = 2.2 Å/);
  assert.match(molecule, /illustrative molecular schematic/);
  assert.notEqual(molecule, app.molecule(1.2, true));
});

test("partial and completely missing errors never masquerade as zero", () => {
  const missing = structuredClone(data);
  const state = { ...initial(), geometry: "h6-r2200" };
  const geometry = workflow.selection(missing, state).geometry;
  const group = geometry.groups.find(item => item.method === "uniform_valid");
  group.mean_absolute_error = null;
  group.dimension_range = null;
  group.complete = false;
  group.completed = 0;
  group.display.error_short = "no saved value";
  group.display.error = "no saved value";
  group.display.dimension = "—";
  const chart = app.errorChart(missing, state);
  assert.equal((chart.match(/class="error-bar/g) || []).length, 3);
  assert.match(chart, /No saved value/);
  assert.doesNotMatch(chart, /class="bar-value">0\.0000/);
  assert.match(app.configurationMap(missing, { ...state, method: "uniform_valid" }), /missing is never zero/);
});

test("primary chart is based on mean errors and saved intervals, not single-row samples", () => {
  const state = { ...initial(), stage: 2 };
  const chart = app.errorChart(data, state);
  for (const value of ["0.1358", "0.3444", "0.2029", "0.3811"]) assert.ok(chart.includes(value));
  assert.doesNotMatch(chart, /0\.353/);
  assert.match(app.comparison(data, state), /0\.83–99\.17/);
  const cisd = app.comparison(data, state, "cisd_minus_circuit", true);
  assert.match(cisd, /2\.5–97\.5/);
  assert.match(cisd, /zero width/);
  assert.match(cisd, /20 circuit rows share 1 distinct selection/);
});

test("failure diagnosis retains nulls and distinct setting scopes", () => {
  for (const state of allStates) {
    const page = app.renderPage(data, { ...state, stage: 4, reliability: "overview" });
    const content = page["stage-content"];
    assert.match(content, /Failure diagnosis always concerns the saved cap-8 rows/);
    assert.ok(content.includes(`cap ${state.cap} · ${state.draws.toLocaleString("en-US")} draws · all four`));
    assert.match(content, /5\.81 mHa/);
    assert.match(content, /seed 210/);
    assert.match(content, /220/);
    assert.match(content, /Recorded energy: null/);
    assert.match(content, /absolute_error/);
    assert.match(content, /Exchange parity is not total spin/);
    assert.match(content, /not a method cost|Neither is a proven optimum/);
    assert.doesNotMatch(content, /which local optimum/);
    const second = app.renderPage(data, { ...state, stage: 4, failure: 1 });
    assert.match(second["stage-content"], /0\.59 mHa/);
    assert.match(second["stage-content"], /seed 220/);
  }
});

test("sensitivity includes every replicate without pooling or ranking", () => {
  const content = app.renderPage(data, { ...initial(), stage: 4, reliability: "preparation" })["stage-content"];
  for (const value of ["0.4035", "0.1942", "0.3256", "−0.0779", "+0.1314"]) assert.ok(content.includes(value));
  for (const replicate of [0,1,2,3]) assert.ok(content.includes(`Replicate ${replicate}`));
  assert.match(content, /not independent molecular datasets/);
  assert.match(content, /objective-call limit/);
  assert.match(content, /unrelated to the zero-parameter ablation/);
  assert.doesNotMatch(content, /winner|pooled mean|best replicate/);
});

test("costs reflect the selected preparation, with deterministic no-shot CISD", () => {
  for (const state of allStates) for (const geometry of workflow.selection(data, state).setting.geometries) {
    const selected = { ...state, geometry: geometry.instance_id, stage: 3 };
    const { preparation } = workflow.selection(data, selected);
    const content = app.renderPage(data, selected)["stage-content"];
    for (const value of [preparation.display.cisd, preparation.display.rhf, preparation.display.fit_energy, preparation.display.circuit]) assert.ok(content.includes(value));
    assert.match(content, /no shots/);
    assert.match(content, /not hardware execution time/);
    assert.match(content, /Scoring reference/);
  }
});

test("all provenance and scientific limits remain available", () => {
  const text = app.renderPage(data, initial())["provenance-panel"].replace(/\s+/g, " ");
  for (const phrase of ["Solver fixes tried on evaluation data", "No quantum advantage", "Pinned inputs", "not independent problem instances"]) {
    assert.ok(text.includes(phrase), phrase);
  }
  for (const input of data.provenance.inputs) assert.ok(text.includes(input.sha256));
});

test("report mismatch is prominent and never links to the refused report", () => {
  const changed = structuredClone(data);
  changed.provenance.report.status = "differs";
  const page = app.renderPage(changed, initial());
  assert.match(page["persistent-status"], /Result report differs/);
  assert.match(page["persistent-status"], /inspect provenance/);
  assert.doesNotMatch(page["provenance-panel"], /href="\/report\//);
});

test("all screens have unique element IDs and no inline styles blocked by CSP", () => {
  for (const mode of ["guided", "evidence"]) for (let stage=0;stage<6;stage++) {
    const markup = Object.values(app.renderPage(data,{...initial(),mode,stage})).join("");
    const ids = [...markup.matchAll(/\sid="([^"]+)"/g)].map(match=>match[1]);
    assert.equal(ids.length,new Set(ids).size, `unique IDs in ${mode} stage ${stage}`);
    assert.doesNotMatch(markup, /\sstyle=|\sonclick=/);
    assert.ok(markup.includes('id="stage-heading" tabindex="-1"'));
  }
});

test("responsive and accessible structure uses native controls without external assets", () => {
  assert.match(controls, /name="viewport"/);
  assert.match(controls, /aria-live="polite"/);
  assert.match(stylesheet, /prefers-reduced-motion: reduce/);
  assert.match(stylesheet, /max-width: 600px/);
  assert.match(stylesheet, /\.stage-footer \{ position: static;/);
  assert.match(stylesheet, /:focus-visible/);
  const page = app.renderPage(data, { ...initial(), stage: 1 });
  const inputMarkup = page.controls;
  for (const [name,count] of [["replicate",4],["geometry",3],["cap",3],["draws",2]]) {
    assert.equal((inputMarkup.match(new RegExp(`type="radio"[^>]+name="${name}"`,"g"))||[]).length,count);
  }
  assert.doesNotMatch(controls+stylesheet, /https?:\/\/|@import|iframe/);
});

test("the first stage introduces spacing before exposing the three budget controls", () => {
  const first = app.renderPage(data, initial()).controls;
  assert.match(first, /name="geometry"/);
  assert.doesNotMatch(first, /name="draws"|name="cap"|name="replicate"/);
  assert.match(first, /Retained selection: 2,048 draws · cap 6 · replicate 0/);
  const budget = app.renderPage(data, { ...initial(), stage: 1 }).controls;
  for (const name of ["draws", "cap", "replicate"]) assert.ok(budget.includes(`name="${name}"`));
});

// Minimal event/focus surface for the real controller; no layout or browser semantics.
function documentStub() {
  const elements = new Map();
  const doc = { activeElement: null };
  function element(id) {
    if (elements.has(id)) return elements.get(id);
    let markup = "";
    const node = { id, hidden:false, dataset:{}, listeners:{}, tagName:"DIV", generated:[],
      addEventListener(name, callback) { this.listeners[name] = callback; },
      focus() { doc.activeElement = this; },
      closest(selector) { return this.dataset.action ? this : null; },
      set innerHTML(value) {
        for (const old of this.generated) elements.delete(old);
        this.generated = []; markup=value;
        for (const match of value.matchAll(/<([a-z][a-z0-9]*)\b([^>]*\bid="([^"]+)"[^>]*)>/g)) {
          const child=element(match[3]); child.tagName=match[1].toUpperCase(); this.generated.push(child.id);
          const attrs=Object.fromEntries([...match[2].matchAll(/([\w-]+)="([^"]*)"/g)].map(part=>[part[1],part[2]]));
          child.type=attrs.type;child.name=attrs.name;child.value=attrs.value;
          child.disabled=/\sdisabled(?:\s|$)/.test(match[2]);child.open=/\sopen(?:\s|$)/.test(match[2]);
          child.dataset={action:attrs['data-action'],value:attrs['data-value']};
        }
      }, get innerHTML() { return markup; }
    };
    elements.set(id,node);return node;
  }
  doc.getElementById=id=>elements.get(id)||null;
  doc.querySelector=selector=>selector==="#provenance summary"?element("provenance-summary"):null;
  for (const id of ["app","workspace","error","loading","announcement","steps","view-controls","persistent-status","controls","stage-intro","stage-content","provenance-panel","stage-footer"]) element(id);
  doc.event=(name,target)=>{let prevented=false;element("app").listeners[name]({target,preventDefault(){prevented=true;}});return prevented;};
  doc.click=id=>{const node=doc.getElementById(id);assert.ok(node,`control exists: ${id}`);return doc.event("click",node);};
  return doc;
}
const response = payload => ({ ok:true, status:200, json:async()=>structuredClone(payload) });

test("controller wires Next/Back, method clicks, selection retention and focus restoration", async () => {
  const doc=documentStub();
  const controller=app.mount(doc,async()=>response(data));
  await controller.verify();
  assert.equal(doc.getElementById("workspace").hidden,false);
  doc.click("next");doc.click("next");
  assert.equal(controller.getState().stage,2);
  assert.equal(doc.activeElement.id,"stage-heading");
  const radio=doc.getElementById("choice-geometry-h6-r2200");
  doc.event("change",radio);
  assert.equal(controller.getState().geometry,"h6-r2200");
  assert.equal(doc.activeElement.id,radio.id);
  assert.match(doc.getElementById("stage-content").innerHTML,/0\.4035/);
  doc.click("method-cisd_informed");
  assert.equal(controller.getState().method,"cisd_informed");
  assert.equal(doc.activeElement.id,"method-cisd_informed");
  doc.click("show-table");
  assert.equal(controller.getState().chart,"table");
  doc.click("back");doc.click("next");
  assert.equal(controller.getState().geometry,"h6-r2200");
  assert.equal(controller.getState().method,"cisd_informed");
  doc.click("mode-evidence");
  assert.equal(controller.getState().mode,"evidence");
  assert.match(doc.getElementById("stage-content").innerHTML,/id="failures"/);
  doc.click("mode-guided");
  assert.equal(controller.getState().stage,2);
  doc.click("reset");
  assert.deepEqual(controller.getState(),initial());
});

test("controller preserves disclosures and links to both reliability panels", async () => {
  const doc=documentStub();const controller=app.mount(doc,async()=>response(data));await controller.verify();
  const provenance=doc.getElementById("provenance");provenance.open=true;doc.event("toggle",provenance);
  doc.click("next");
  assert.ok(controller.getState().openDetails.includes("provenance"));
  assert.equal(doc.getElementById("provenance").open,true);
  doc.click("inspect-failures");
  assert.equal(controller.getState().stage,4);
  assert.equal(controller.getState().reliability,"failures");
  doc.click("failure-1");
  assert.match(doc.getElementById("stage-content").innerHTML,/0\.59 mHa/);
  doc.click("reliability-preparation");
  assert.equal(controller.getState().reliability,"preparation");
  doc.click("next");
  assert.equal(controller.getState().stage,5);
});

test("verification failures clear every result and retry restores verified selections", async () => {
  const doc=documentStub();let fail=false;
  const controller=app.mount(doc,async()=>fail?{ok:false,status:503,json:async()=>({kind:"provenance_error",error:"Pinned inputs failed",problems:["<script>not markup</script>"]})}:response(data));
  await controller.verify();doc.click("next");
  fail=true;await controller.verify();
  assert.equal(controller.getData(),null);
  assert.equal(doc.getElementById("workspace").hidden,true);
  for (const region of ["stage-content","provenance-panel","persistent-status","controls"]) assert.equal(doc.getElementById(region).innerHTML,"");
  const error=doc.getElementById("error").innerHTML;
  assert.match(error,/No results are displayed/);assert.match(error,/&lt;script&gt;/);assert.doesNotMatch(error,/<script>/);
  fail=false;await controller.verify();
  assert.equal(controller.getState().stage,1);
  assert.equal(doc.getElementById("workspace").hidden,false);
});

test("network and unreadable-response failures never display cached results", async () => {
  for (const fetcher of [async()=>{throw Error("offline");},async()=>({ok:true,status:200,json:async()=>{throw Error("bad JSON");}})]) {
    const doc=documentStub();const controller=app.mount(doc,fetcher);await controller.verify();
    assert.equal(doc.getElementById("workspace").hidden,true);
    assert.equal(controller.getData(),null);
    assert.equal(doc.getElementById("stage-content").innerHTML,"");
    assert.match(doc.getElementById("error").innerHTML,/No results are displayed/);
  }
});
