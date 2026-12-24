<script lang="ts">
import { untrack } from "svelte";
import type { Box } from "#lib/contract.ts";
import ScanView from "./ScanView.svelte";

let {
  input,
  overlay,
  start,
  width,
  height,
  boxes = [],
  showOverlay,
  label,
  overlayLabel,
}: {
  input: string[];
  overlay: string[] | null;
  start: number;
  width: number;
  height: number;
  boxes?: Box[];
  showOverlay: boolean;
  label: string;
  overlayLabel: string;
} = $props();

let depth = $state(untrack(() => start));
const shown = $derived(
  boxes.filter((b) => b.slices === null || (b.slices.first <= depth && depth <= b.slices.last)),
);
const boxSlices = $derived(
  [...new Set(boxes.flatMap((b) => (b.slices ? [b.slices.first] : [])))].toSorted((a, b) => a - b),
);
</script>

<ScanView
  input={input[depth] ?? ""}
  overlay={overlay?.[depth] ?? null}
  {showOverlay}
  {width}
  {height}
  boxes={shown}
  alt="Slice {depth + 1} of {input.length} of the scan as the model saw it{overlay || boxes.length
    ? `, with ${overlayLabel}`
    : ''}."
/>
<label
  class="mt-3 flex items-center gap-3 font-mono text-[11px] text-[var(--color-viewer-foreground)]"
>
  <span class="shrink-0 uppercase">Slice</span>
  <input
    type="range"
    min="0"
    max={input.length - 1}
    bind:value={depth}
    aria-label="Slice of {label}"
    aria-valuetext="Slice {depth + 1} of {input.length}"
    class="h-1 w-full cursor-pointer accent-[var(--color-primary)]"
  />
  <span class="w-14 shrink-0 text-right tabular-nums">{depth + 1} / {input.length}</span>
</label>
{#if boxSlices.length > 0}
  <div
    class="mt-2 flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-[var(--color-viewer-foreground)]"
  >
    <span class="uppercase">Boxes on</span>
    {#each boxSlices.slice(0, 12) as slice (slice)}
      <button
        type="button"
        onclick={() => (depth = slice)}
        class="rounded-[var(--radius-sm)] px-1.5 py-0.5 tabular-nums transition-[background-color,scale] duration-150 hover:bg-white/10 active:scale-[0.97]"
        aria-label="Go to slice {slice + 1}"
      >
        {slice + 1}
      </button>
    {/each}
  </div>
{/if}
