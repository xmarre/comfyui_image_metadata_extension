import assert from "node:assert/strict";
import test from "node:test";

import { removeEmbeddedWorkflowSnapshots } from "../web/workflow_snapshots.js";

const workflow = (fields = {}) => ({ nodes: [], links: [], ...fields });

test("removes the copy from a sidecar and from a saved workflow", () => {
  const graphData = workflow({
    workflow: workflow({ extensions: { workflow: workflow() } }),
    extensions: { workflow: workflow(), seed_widgets: { 3: 0 } },
  });

  removeEmbeddedWorkflowSnapshots(graphData);

  assert.deepEqual(graphData, workflow({ extensions: { seed_widgets: { 3: 0 } } }));
});

test("keeps a `workflow` value that is not a workflow document", () => {
  const graphData = workflow({ workflow: "name", extensions: { workflow: { id: 1 } } });
  const expected = structuredClone(graphData);

  removeEmbeddedWorkflowSnapshots(graphData);

  assert.deepEqual(graphData, expected);
});

test("accepts graph data without extension fields", () => {
  for (const graphData of [undefined, null, workflow(), workflow({ extensions: null })]) {
    assert.doesNotThrow(() => removeEmbeddedWorkflowSnapshots(graphData));
  }
});
