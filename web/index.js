import { app } from "../../scripts/app.js";
import { removeSidecarWorkflowCopies } from "./workflow_snapshots.js";

app.registerExtension({
  name: "comfyui_image_metadata_extension.SidecarWorkflowCopies",
  beforeConfigureGraph: removeSidecarWorkflowCopies,
});
