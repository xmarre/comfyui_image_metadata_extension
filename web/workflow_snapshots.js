/**
 * Older JSON sidecars hold a second copy of the workflow under a top-level
 * `workflow` key. The frontend keeps unknown top-level keys and writes them back
 * under `extensions`, so a loaded copy stays in every later save.
 */
function isWorkflowDocument(value) {
  return (
    value !== null &&
    typeof value === "object" &&
    Array.isArray(value.nodes) &&
    Array.isArray(value.links)
  );
}

/** Removes embedded workflow copies from `graphData` in place. */
export function removeEmbeddedWorkflowSnapshots(graphData) {
  for (const container of [graphData, graphData?.extensions]) {
    if (isWorkflowDocument(container?.workflow)) delete container.workflow;
  }
}
