import assert from "node:assert/strict";
import test from "node:test";

import { removeSidecarWorkflowCopies } from "../web/workflow_snapshots.js";

const workflow = (fields = {}) => ({
  last_node_id: 0,
  last_link_id: 0,
  nodes: [],
  links: [],
  version: 0.4,
  ...fields,
});

function cleaned(graphData) {
  removeSidecarWorkflowCopies(graphData);
  return graphData;
}

test("removes the copy that a sidecar holds", () => {
  const document = workflow({ extensions: { seed_widgets: { 3: 0 } } });

  assert.deepEqual(cleaned({ ...document, workflow: structuredClone(document) }), document);
});

test("removes the nested copies that a later save kept", () => {
  const nested = workflow({ extensions: { workflow: workflow() } });

  assert.deepEqual(
    cleaned(workflow({ extensions: { workflow: nested, seed_widgets: { 3: 0 } } })),
    workflow({ extensions: { seed_widgets: { 3: 0 } } }),
  );
});

test("keeps other data stored under a `workflow` key", () => {
  for (const value of ["name", null, { id: 1 }, { nodes: [], edges: [] }, { nodes: [], links: [] }]) {
    const graphData = workflow({ workflow: value, extensions: { workflow: value } });

    assert.deepEqual(cleaned(structuredClone(graphData)), graphData);
  }
});

test("keeps `workflow` keys outside the graph's own extension fields", () => {
  const graphData = workflow({
    nodes: [{ id: 1, properties: { workflow: workflow() } }],
    extra: { workflow: workflow() },
    extensions: { history: { workflow: workflow() } },
  });

  assert.deepEqual(cleaned(structuredClone(graphData)), graphData);
});

test("accepts graph data without extension fields", () => {
  for (const graphData of [undefined, null, workflow(), workflow({ extensions: null })]) {
    assert.doesNotThrow(() => removeSidecarWorkflowCopies(graphData));
  }
});
