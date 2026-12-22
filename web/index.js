import { app } from "../../scripts/app.js";
import { removeEmbeddedWorkflowSnapshots } from "./workflow_snapshots.js";

app.registerExtension({
  name: "comfyui_image_metadata_extension.WorkflowSnapshotCleanup",
  beforeConfigureGraph(graphData) {
    removeEmbeddedWorkflowSnapshots(graphData);
  },
});
