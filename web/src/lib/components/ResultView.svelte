<script lang="ts">
import { Switch } from "@sivir-ui/svelte/components/switch";
import type { Prediction } from "#lib/contract.ts";
import { formatLabel, formatLatency, OVERLAY, verdict } from "#lib/format.ts";
import BoxList from "./BoxList.svelte";
import ProbabilityBars from "./ProbabilityBars.svelte";
import ScanView from "./ScanView.svelte";
import SegmentLegend from "./SegmentLegend.svelte";
import SliceViewer from "./SliceViewer.svelte";
import VerdictBadge from "./VerdictBadge.svelte";

let { id, prediction, sourceLabel }: { id: string; prediction: Prediction; sourceLabel: string } =
  $props();

const DEFAULT_SCORE = 0.5;
let showOverlay = $state(true);
let showAllBoxes = $state(false);

const classification = $derived(prediction.classification);
const outcome = $derived(classification ? verdict(classification, prediction.truth) : "unknown");
const overlay = $derived(OVERLAY[prediction.task]);
const hasLayer = $derived(
  !prediction.precomputed && (prediction.image.overlayPng !== null || prediction.boxes !== null),
);
const boxes = $derived(
  (prediction.boxes ?? []).filter((b) => showAllBoxes || b.score >= DEFAULT_SCORE),
);
const headline = $derived.by(() => {
  if (prediction.precomputed) return "Published result";
  if (classification) {
    return classification.predicted.length === 0
      ? "No finding above the threshold"
      : classification.predicted.map(formatLabel).join(", ");
  }
  if (prediction.boxes) {
    const count = prediction.boxes.filter((b) => b.score >= DEFAULT_SCORE).length;
    return count === 0
      ? "No box scored 0.5 or more"
      : `${count} ${count === 1 ? "finding" : "findings"} scored 0.5 or more`;
  }
  const segments = prediction.segments ?? [];
  return segments.length === 0
    ? "No structure found"
    : segments.map((s) => formatLabel(s.label)).join(", ");
});
</script>

<section aria-labelledby={id}>
  <div class="rounded-[var(--radius-xl)] bg-[var(--color-viewer)] p-4 sm:p-5">
    <h2 {id} tabindex="-1" class="sr-only">Result for {sourceLabel}</h2>
    <p class="mb-3 font-mono text-[11px] text-[var(--color-viewer-foreground)]">
      {sourceLabel} · {formatLatency(prediction.latencyMs)}
    </p>
    <div class="mx-auto max-w-[640px]">
      {#if prediction.slices}
        <SliceViewer
          input={prediction.slices.input}
          overlay={prediction.slices.overlay}
          start={prediction.slices.start}
          width={prediction.image.width}
          height={prediction.image.height}
          {boxes}
          {showOverlay}
          label={sourceLabel}
          overlayLabel={overlay.alt}
        />
      {:else}
        <ScanView
          input={prediction.image.inputPng}
          overlay={prediction.image.overlayPng}
          {showOverlay}
          width={prediction.image.width}
          height={prediction.image.height}
          {boxes}
          alt={prediction.precomputed
            ? "The published figure for this test case."
            : `The scan as the model saw it, with ${overlay.alt}.`}
        />
      {/if}
    </div>
  </div>

  <div class="mt-4 rounded-[var(--radius-xl)] bg-card p-5 shadow-[var(--elevation-control)]">
    <div class="flex flex-wrap items-start justify-between gap-3">
      <div>
        <p class="text-[12px] text-foreground-muted">Model output</p>
        <p class="mt-0.5 text-[20px] leading-tight font-semibold tracking-[-0.015em]">{headline}</p>
      </div>
      {#if outcome !== "unknown" && prediction.truth !== null}
        <VerdictBadge verdict={outcome} truth={formatLabel(prediction.truth)} />
      {:else if prediction.truth !== null}
        <p class="text-[12px] text-foreground-muted">Reference: {prediction.truth}</p>
      {/if}
    </div>

    {#if hasLayer}
      <div class="mt-4 flex flex-wrap gap-x-6 gap-y-2">
        <Switch bind:checked={showOverlay} label="Show {overlay.name}" />
        {#if prediction.boxes && prediction.boxes.some((b) => b.score < DEFAULT_SCORE)}
          <Switch bind:checked={showAllBoxes} label="Include boxes under 0.5" />
        {/if}
      </div>
    {/if}

    {#each prediction.notes as note (note)}
      <p class="mt-4 rounded-[var(--radius-md)] bg-secondary px-3 py-2 text-[12px]">{note}</p>
    {/each}

    {#if classification}
      <div class="mt-5">
        <ProbabilityBars {classification} />
      </div>
      {#if classification.threshold !== null}
        <p class="mt-3 text-[12px] text-foreground-muted">
          Decision threshold <span class="font-mono tabular-nums">
            {classification.threshold.toFixed(2)}
          </span>, chosen on validation data.
        </p>
      {/if}
    {/if}
    {#if prediction.boxes && !prediction.precomputed}
      <div class="mt-5">
        <BoxList boxes={prediction.boxes} threshold={showAllBoxes ? 0 : DEFAULT_SCORE} />
      </div>
    {/if}
    {#if prediction.segments}
      <div class="mt-5"><SegmentLegend segments={prediction.segments} /></div>
    {/if}

    <p class="mt-3 border-t border-border pt-3 text-[12px] text-foreground-muted">
      {overlay.explanation}
      {prediction.disclaimer}
    </p>
  </div>
</section>
