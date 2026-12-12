import fs from "node:fs";
import assert from "node:assert/strict";
import { gunzipSync } from "node:zlib";
import { findCell, review, policies } from "../website/engine.mjs";
const d = JSON.parse(fs.readFileSync("website/evidence.json"));
assert.deepEqual(
  JSON.parse(gunzipSync(fs.readFileSync("website/evidence.json.gz"))),
  d,
);
const original = fs
  .readFileSync("results/first-cells.jsonl", "utf8")
  .trim()
  .split("\n")
  .map(JSON.parse);
let n = 0;
for (const source of original) {
  const s = {
    dataset: source.dataset,
    seed: source.seed,
    mode: source.mode,
    rate: source.nominal_rate,
    depth: 5,
    policy: "agreement",
  };
  const c = findCell(d, s);
  assert.equal(c.logits_sha256, source.logits_sha256);
  assert.deepEqual(c.route, source.route);
  for (const policy of Object.keys(policies)) {
    s.policy = policy;
    for (let depth = 1; depth <= 10; depth++) {
      s.depth = depth;
      const r = review(d, s, "a note");
      const expect = source.methods[policy];
      const { selected_query_positions, ...metrics } = expect.metrics;
      assert.deepEqual(r.result, {
        metrics,
        layer_equivalents: expect.layer_equivalents,
      });
      assert.equal(r.inspected_depth, depth);
      for (const kind of ["single_a", "single_b", "paired"]) {
        const { selected_query_positions, ...m } =
          source.layers[depth - 1][kind];
        assert.deepEqual(r.inspected_layer[kind], m);
      }
      assert.equal(r.note, "a note");
      n++;
    }
  }
}
const rows = [];
for (const dataset of ["pageblocks", "optdigits", "pendigits", "landsat"])
  for (let seed = 0; seed < 8; seed++)
    for (const mode of ["heldout", "siblings"])
      for (const rate of [0, 0.05, 0.1, 0.2]) {
        const c = findCell(d, { dataset, seed, mode, rate }),
          m = c.methods.agreement.metrics;
        rows.push(
          [
            dataset,
            seed,
            mode,
            String(rate),
            m.auroc.toFixed(3),
            m.average_precision.toFixed(3),
            (100 * m.precision_at_102).toFixed(2) + "%",
            "10 / max 10",
            "Depth 5 · forced cap",
          ].join("|"),
        );
      }
let h = 2166136261;
for (const ch of rows.join("\n"))
  h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;
assert.equal(
  h,
  236195499,
  "256 native rendered condition/metric/decision records",
);
console.log(
  JSON.stringify({
    status: "pass",
    export_states: n,
    conditions: d.cells.length,
    native_rendered_record_fnv1a: h,
    scope:
      "Every saved condition, seven policies, ten inspected depths; native agreement metrics for all256 conditions match digest.",
  }),
);
