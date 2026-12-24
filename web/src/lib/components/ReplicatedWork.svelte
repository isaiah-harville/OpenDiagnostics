<script lang="ts">
import { groupByCategory } from "#lib/catalog.ts";
import {
  asSentence,
  formatAuthors,
  formatIdentifier,
  formatInterval,
  metricName,
  placement,
} from "#lib/format.ts";
import type { Replication, Work } from "#lib/server/methods.ts";

let { replications }: { replications: Replication[] } = $props();

const groups = $derived(groupByCategory(replications));

const ROLES: Record<Work["role"], string> = {
  architecture: "Architecture",
  recipe: "Training recipe",
  protocol: "Protocol",
  dataset: "Dataset",
};

const PLACEMENT = {
  above: "above our 95% interval",
  inside: "inside our 95% interval",
  below: "below our 95% interval",
};
</script>

<div class="grid gap-8">
  {#each groups as group, i (group.category)}
    <section aria-labelledby="replicated-{i}">
      <h3 id="replicated-{i}" class="mb-3 text-[15px] font-semibold tracking-[-0.01em]">
        {group.category}
        <span class="ml-1.5 font-mono text-[12px] font-normal text-foreground-muted tabular-nums">
          {group.models.length}
        </span>
      </h3>
      <ul
        class="divide-y divide-border overflow-hidden rounded-[var(--radius-xl)] bg-card shadow-[var(--elevation-control)]"
      >
        {#each group.models as { model, benchmark, works } (model.id)}
          <li class="grid gap-x-8 gap-y-4 px-5 py-5 md:grid-cols-[15rem_minmax(0,1fr)]">
            <div>
              <a
                href="/models/{model.id}"
                class="text-[14px] font-medium text-foreground underline-offset-4 hover:text-primary hover:underline"
              >
                {model.scanType}
              </a>
              <p class="mt-0.5 text-[12px] text-foreground-muted">{model.question}</p>
              <p class="mt-2 font-mono text-[11px] text-foreground-muted [overflow-wrap:anywhere]">
                {model.id}
              </p>
            </div>
            <ol class="grid gap-4">
              {#each works as work (work.reference.url + work.role)}
                <li class="grid gap-x-4 gap-y-1 text-[13px] sm:grid-cols-[7.5rem_minmax(0,1fr)]">
                  <span class="text-[12px] text-foreground-muted sm:pt-px">{ROLES[work.role]}</span>
                  <div class="min-w-0">
                    <p class="leading-relaxed">
                      {formatAuthors(work.reference)}
                      <span class="font-medium">{asSentence(work.reference.title)}</span>
                      <span class="text-foreground-muted">
                        {work.reference.venue} ({work.reference.year}).
                      </span>
                      <a
                        href={work.reference.url}
                        rel="noopener"
                        class="font-mono text-[12px] text-primary underline-offset-4 [overflow-wrap:anywhere] hover:underline"
                      >
                        {formatIdentifier(work.reference.url)}
                      </a>
                    </p>
                    <p class="mt-1 text-foreground-muted">
                      <span class="text-foreground">We took:</span>
                      {work.took}
                    </p>
                    {#if work.result}
                      {@const result = work.result}
                      <div class="mt-3 rounded-[var(--radius-lg)] bg-secondary px-4 py-3">
                        <dl
                          class="grid grid-cols-2 gap-x-6 gap-y-1 sm:flex sm:flex-wrap sm:items-baseline"
                        >
                          <div>
                            <dt class="text-[12px] text-foreground-muted">
                              Ours, test {metricName(result.metric)}
                            </dt>
                            <dd class="font-mono font-medium tabular-nums">
                              {result.ours ? result.ours.value.toFixed(3) : "Not measured"}
                              {#if result.ours}
                                <span class="block text-[11px] font-normal text-foreground-muted">
                                  95% CI {formatInterval(result.ours)}
                                </span>
                              {/if}
                            </dd>
                          </div>
                          <div>
                            <dt class="text-[12px] text-foreground-muted">
                              Reported, {metricName(result.metric)}
                            </dt>
                            <dd class="font-mono font-medium tabular-nums">
                              {result.theirs.toFixed(3)}
                              {#if result.ours}
                                <span class="block text-[11px] font-normal text-foreground-muted">
                                  {PLACEMENT[placement(result.theirs, result.ours)]}
                                </span>
                              {/if}
                            </dd>
                          </div>
                        </dl>
                        <p class="mt-2 text-[12px] leading-relaxed text-foreground-muted">
                          Reported for {result.method}, in
                          <a
                            href={result.url}
                            rel="noopener"
                            class="text-primary underline-offset-4 hover:underline"
                          >
                            {result.source}
                          </a>.
                          {#if result.difference}
                            <span class="text-foreground">Protocol difference:</span>
                            {result.difference}
                          {:else}
                            Same benchmark and protocol as ours.
                          {/if}
                        </p>
                      </div>
                    {/if}
                  </div>
                </li>
              {/each}
            </ol>
          </li>
        {/each}
      </ul>
    </section>
  {/each}
</div>
