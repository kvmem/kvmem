<script lang="ts">
  import "../app.css";
  import * as Tooltip from "@ggml-org/llama-ui/ui/tooltip";
  let { children } = $props();
</script>

<Tooltip.Provider>{@render children()}</Tooltip.Provider>
