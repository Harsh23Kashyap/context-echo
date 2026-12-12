export const names = {
  optdigits: "Optical digits",
  pendigits: "Pen digits",
  landsat: "Landsat",
  pageblocks: "Page blocks",
};
export const policies = {
  agreement: "Agreement rule",
  pair3: "Paired depth 3",
  pair4: "Paired depth 4",
  pair5: "Paired depth 5",
  single5: "Single depth 5",
  single10: "Single depth 10",
  matched_single: "Matched single-context depth",
};
export const pct = (v) => (100 * v).toFixed(2) + "%";
export function findCell(data, state) {
  const c = data.cells.find(
    (c) =>
      c.dataset === state.dataset &&
      c.seed === +state.seed &&
      c.mode === state.mode &&
      c.nominal_rate === +state.rate,
  );
  if (!c) throw Error("Unknown saved condition");
  return c;
}
export function review(data, state, note) {
  const c = findCell(data, state);
  if (
    !Object.hasOwn(policies, state.policy) ||
    !Number.isInteger(state.depth) ||
    state.depth < 1 ||
    state.depth > 10
  )
    throw Error("Invalid review state");
  return {
    schema: 1,
    study: "Context Echo",
    condition: {
      dataset: c.dataset,
      seed: c.seed,
      mode: c.mode,
      nominal_rate: c.nominal_rate,
      actual_context_pollution: c.actual_context_pollution,
    },
    policy: state.policy,
    policy_name: policies[state.policy],
    result: c.methods[state.policy],
    frozen_route: c.route,
    inspected_depth: state.depth,
    inspected_layer: c.layers[state.depth - 1],
    note: String(note).slice(0, 3000),
    provenance: {
      protocol_commit: data.protocol_commit,
      first_results_commit: data.first_results_commit,
      cells_sha256: data.cells_sha256,
      logits_file: c.logits_file,
      logits_sha256: c.logits_sha256,
    },
    limits: [
      "All ten layers were executed for research. Layer-equivalents are not measured speedup.",
      "Authored four-dataset anomaly diagnostic; not the full paper benchmark or trained ROUT router.",
      "A forced cap is not an agreement-triggered exit.",
      "Notes are manual observations, separate from saved model results.",
    ],
  };
}
export function noteKey(state) {
  return (
    "context-echo:v1:" +
    JSON.stringify([state.dataset, +state.seed, state.mode, +state.rate])
  );
}
