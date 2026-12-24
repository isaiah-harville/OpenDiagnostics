<script lang="ts">
import type { Box } from "#lib/contract.ts";
import { formatLabel } from "#lib/format.ts";

let { boxes, threshold }: { boxes: Box[]; threshold: number } = $props();

const shown = $derived(boxes.filter((b) => b.score >= threshold).slice(0, 20));
</script>

{#if shown.length === 0}
  <p class="text-[13px] text-foreground-muted">
    The detector returned {boxes.length} {boxes.length === 1 ? "box" : "boxes"}, none scoring
    {threshold.toFixed(1)} or more.
  </p>
{:else}
  <table class="w-full text-[13px]">
    <caption class="sr-only">Detected boxes, highest score first</caption>
    <thead class="text-[12px] text-foreground-muted">
      <tr>
        <th scope="col" class="pb-2 text-left font-medium">Finding</th>
        <th scope="col" class="pb-2 text-left font-medium">Where</th>
        <th scope="col" class="pb-2 text-right font-medium">Score</th>
      </tr>
    </thead>
    <tbody class="divide-y divide-border">
      {#each shown as box, index (index)}
        <tr>
          <th scope="row" class="py-2 text-left font-normal">{formatLabel(box.label)}</th>
          <td class="py-2 font-mono text-[12px] text-foreground-muted tabular-nums">
            {#if box.slices}
              slices {box.slices.first + 1} to {box.slices.last + 1}
            {:else}
              {Math.round(box.x2 - box.x1)} x {Math.round(box.y2 - box.y1)} px
            {/if}
          </td>
          <td class="py-2 text-right font-mono tabular-nums">{box.score.toFixed(2)}</td>
        </tr>
      {/each}
    </tbody>
  </table>
{/if}
