<script lang="ts">
import { groupByCategory } from "#lib/catalog.ts";
import ModelCatalog from "#lib/components/ModelCatalog.svelte";
import type { PageData } from "./$types";

let { data }: { data: PageData } = $props();
</script>

<svelte:head>
  <title>Model catalog | OpenDiagnostics</title>
  <meta
    name="description"
    content="Open research models for medical image classification, detection and segmentation, with test metrics and 95% confidence intervals."
  />
</svelte:head>

<header
  class="grid gap-6 border-b border-border pb-8 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] md:items-end"
>
  <div>
    <h1 class="text-[28px] leading-tight font-semibold tracking-[-0.02em]">Model catalog</h1>
    <p class="mt-2 max-w-2xl text-[14px] leading-relaxed text-foreground-muted">
      Classifiers, detectors and segmentation models trained on public medical imaging benchmarks.
      Each model reports its headline test metric with a 95% bootstrap interval, and its weights,
      predictions, and training run are public. Open a model to run it on a test case or your own
      scan, as an image, DICOM, NIfTI or MetaImage file.
    </p>
  </div>
  <dl class="grid grid-cols-2 gap-6 text-[12px] md:justify-self-end">
    <div>
      <dt class="text-foreground-muted">Models</dt>
      <dd class="mt-0.5 font-mono text-[18px] font-medium tabular-nums">
        {data.catalog.kind === "ready" ? data.catalog.models.length : 0}
      </dd>
    </div>
    <div>
      <dt class="text-foreground-muted">Imaging types</dt>
      <dd class="mt-0.5 font-mono text-[18px] font-medium tabular-nums">
        {data.catalog.kind === "ready" ? groupByCategory(data.catalog.models).length : 0}
      </dd>
    </div>
  </dl>
</header>

<section aria-labelledby="models-heading" class="mt-8">
  <h2 id="models-heading" class="sr-only">Models</h2>
  {#if data.catalog.kind === "unavailable"}
    <p role="alert" class="rounded-[var(--radius-lg)] bg-error-soft px-4 py-4 text-error">
      The model service is not responding, so the catalog could not be loaded. Reload the page in a
      minute.
    </p>
  {:else if data.catalog.models.length === 0}
    <p class="rounded-[var(--radius-lg)] bg-secondary px-4 py-6 text-foreground-muted">
      No models are being served yet. A model appears here once its training run is published.
    </p>
  {:else}
    <ModelCatalog models={data.catalog.models} />
    <p class="mt-3 text-[12px] text-foreground-muted">
      Metrics are measured on each benchmark's held-out test split: AUROC for classifiers (the mean
      over classes for multiclass and multilabel tasks), mAP at IoU 0.5 or the LUNA16 CPM for
      detectors, and Dice for segmentation.
    </p>
  {/if}
</section>
