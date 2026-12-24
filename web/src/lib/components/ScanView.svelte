<script lang="ts">
import type { Box } from "#lib/contract.ts";
import { formatLabel } from "#lib/format.ts";

let {
  input,
  overlay = null,
  showOverlay = true,
  width,
  height,
  boxes = [],
  alt,
}: {
  input: string;
  overlay?: string | null;
  showOverlay?: boolean;
  width: number;
  height: number;
  boxes?: Box[];
  alt: string;
} = $props();
</script>

<figure class="relative min-w-0 overflow-hidden rounded-[var(--radius-md)] bg-black">
  <img src={input} {alt} {width} {height} class="block h-auto w-full [image-rendering:pixelated]" />
  {#if overlay}
    <img
      src={overlay}
      alt=""
      aria-hidden="true"
      {width}
      {height}
      class={[
        "pointer-events-none absolute inset-0 h-full w-full transition-opacity duration-150 [image-rendering:pixelated]",
        showOverlay ? "opacity-100" : "opacity-0",
      ]}
    />
  {/if}
  {#if boxes.length > 0 && showOverlay}
    <svg
      viewBox="0 0 {width} {height}"
      class="pointer-events-none absolute inset-0 h-full w-full"
      aria-hidden="true"
    >
      {#each boxes as box, index (index)}
        <rect
          x={box.x1}
          y={box.y1}
          width={Math.max(1, box.x2 - box.x1)}
          height={Math.max(1, box.y2 - box.y1)}
          fill="none"
          stroke="var(--color-box)"
          stroke-width="2"
          vector-effect="non-scaling-stroke"
        />
        <text
          x={box.x1}
          y={Math.max(box.y1 - 3, 9)}
          fill="var(--color-box)"
          font-size={Math.max(9, width / 40)}
          class="font-mono"
        >
          {formatLabel(box.label)} {box.score.toFixed(2)}
        </text>
      {/each}
    </svg>
  {/if}
</figure>
