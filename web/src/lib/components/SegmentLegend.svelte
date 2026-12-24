<script lang="ts">
import type { Prediction } from "#lib/contract.ts";
import { formatLabel } from "#lib/format.ts";

let { segments }: { segments: NonNullable<Prediction["segments"]> } = $props();
</script>

{#if segments.length === 0}
  <p class="text-[13px] text-foreground-muted">The model labelled every voxel as background.</p>
{:else}
  <table class="w-full text-[13px]">
    <caption class="sr-only">Predicted structures and their volumes</caption>
    <thead class="text-[12px] text-foreground-muted">
      <tr>
        <th scope="col" class="pb-2 text-left font-medium">Structure</th>
        <th scope="col" class="pb-2 text-right font-medium">Volume</th>
      </tr>
    </thead>
    <tbody class="divide-y divide-border">
      {#each segments as segment (segment.label)}
        <tr>
          <th scope="row" class="flex items-center gap-2 py-2 text-left font-normal">
            <span
              class="size-2.5 shrink-0 rounded-full"
              style:background-color={segment.color}
              aria-hidden="true"
            ></span>
            {formatLabel(segment.label)}
          </th>
          <td class="py-2 text-right font-mono tabular-nums">{segment.volumeMl.toFixed(1)} mL</td>
        </tr>
      {/each}
    </tbody>
  </table>
{/if}
