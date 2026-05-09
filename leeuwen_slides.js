// Minimal 5-slide deck on the Leeuwen agent architecture.
// No colors, default font, default 4:3 layout — opens cleanly in Google Slides.

const pptxgen = require("pptxgenjs");
const pres = new pptxgen();

// Default Google Slides format is 16:9, but the user said "default" — keep pptxgenjs default (10x7.5, 4:3-like).
// Actually pptxgenjs default LAYOUT_WIDE is 13.333x7.5 (16:9). We'll use that to match Google Slides default.
pres.layout = "LAYOUT_WIDE";

const TITLE_OPTS = {
  x: 0.5, y: 0.4, w: 12.3, h: 0.8,
  fontSize: 28, bold: true, fontFace: "Arial",
};

const BODY_OPTS = {
  x: 0.5, y: 1.4, w: 12.3, h: 5.7,
  fontSize: 16, fontFace: "Arial",
  paraSpaceAfter: 6,
};

function addSlide(title, bullets) {
  const slide = pres.addSlide();
  slide.addText(title, TITLE_OPTS);
  slide.addText(
    bullets.map(b => ({
      text: b.text,
      options: { bullet: b.bullet !== false, indentLevel: b.indent || 0 },
    })),
    BODY_OPTS
  );
}

// ---------- Slide 1: Overview ----------
addSlide("Leeuwen: An Adaptive Multi-Hop Deep-Search QA Agent", [
  { text: "Decomposes a complex question into ordered sub-question (hops) chains" },
  { text: "Runs multiple decomposition perturbations in parallel for diversity" },
  { text: "Reconciles all per-perturbation traces into a single merged hop DAG" },
  { text: "A judge LLM reads the DAG: either commits to a final answer, or picks frontiers to extend" },
  { text: "Loops until confident, budget-exhausted, or max_iterations reached" },
  { text: "Synthesizer LLM produces a best-effort answer from DAG leaves on fallback" },
]);

// ---------- Slide 2: Pipeline ----------
addSlide("Per-Iteration Pipeline", [
  { text: "1. Hint generation (cheap LLM): produces N diverse system-prompt variants" },
  { text: "2. Planning (mid LLM): each hint -> ordered Hop list (decompose / decompose_from_node)" },
  { text: "3. Execution (cheap ReAct proposer): same-order hops parallel, different orders sequential" },
  { text: "    Tools: search, fetch, extract, rerank, commit — all traced via @traced primitives" },
  { text: "4. Reconcile (no LLM): build_hop_dag merges members by goal-similarity (BoW or embedding)" },
  { text: "5. Judge (mid LLM): confident -> answer; else frontiers (member_key, hint, reason)" },
  { text: "6. Re-root: build_plans_from_frontiers extends from a frontier's committed value" },
]);

// ---------- Slide 3: Reconciliation & DAG ----------
addSlide("Reconciliation: From Traces to a Merged Hop DAG", [
  { text: "Each ok-status Trace yields one HopMember per hop (perturbation_id, order, goal, value, lineage)" },
  { text: "HopMembers with similar goals are merged into a single HopNode" },
  { text: "Parents wired by (perturbation_id, order-1) lookup; re-rooted plans link to anchor member" },
  { text: "Trace lineage is first-class: derived_from chains let us recover the search -> fetch -> extract path" },
  { text: "Surrogate fallback: failed extracts mark dead ends without breaking the DAG" },
  { text: "Result: a HopDAG of merged sub-goals with cross-perturbation corroboration" },
]);

// ---------- Slide 4: Judge & Iteration ----------
addSlide("Judge-Driven Iteration & Frontier Re-Rooting", [
  { text: "Proposer never self-terminates — judge is the only confidence authority" },
  { text: "Judge sees the DAG (rendered as ASCII chains) plus the original question" },
  { text: "Confident path: returns the final answer, agent exits" },
  { text: "Uncertain path: picks up to N frontier MEMBERS (not nodes) at any depth" },
  { text: "Each frontier ships with a custom hint and reason for the next planning round" },
  { text: "Planner re-roots from the frontier's committed value, extending toward the question" },
  { text: "Synthesizer (expensive LLM) only fires on iteration exhaustion — picks best leaf" },
]);

// ---------- Slide 5: Key Design Decisions ----------
addSlide("Key Design Decisions", [
  { text: "Perturbation ensemble: cheap diversity that compounds via DAG merging" },
  { text: "Ordered hops with parallel-within-order, serial-across-order — simple dependency model" },
  { text: "DAG (not tree): same goal reached by multiple paths becomes one node with many members" },
  { text: "Tiered LLMs: cheap for hints/proposer, mid for planning/judging, expensive only as fallback" },
  { text: "Trace-first design: every primitive call is recorded with lineage for post-hoc reasoning" },
  { text: "No JSON schema in prompts — post-hoc validation with retry-on-correction" },
  { text: "Budget as hard constraint: per-hop search/fetch/token/step caps; partial traces still feed the DAG" },
]);

pres.writeFile({ fileName: "leeuwen_architecture.pptx" })
  .then(name => console.log("Wrote", name));
