/**
 * Older JSON sidecars hold a second copy of the workflow under a top-level
 * `workflow` key. The frontend keeps unknown top-level keys and writes them back
 * under `extensions`, so a loaded copy stays in every later save.
 */
function isSerializedWorkflow(value) {
  return (
    Array.isArray(value?.nodes) &&
    Array.isArray(value.links) &&
    "last_node_id" in value &&
    "last_link_id" in value &&
    typeof value.version === "number"
  );
}

/** Removes the copies that JSON sidecars left in `graphData`, in place. */
export function removeSidecarWorkflowCopies(graphData) {
  for (const container of [graphData, graphData?.extensions]) {
    if (isSerializedWorkflow(container?.workflow)) delete container.workflow;
  }
}
