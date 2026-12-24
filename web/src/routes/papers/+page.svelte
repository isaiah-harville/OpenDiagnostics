<script lang="ts">
import ReplicatedWork from "#lib/components/ReplicatedWork.svelte";
import type { PageData } from "./$types";

let { data }: { data: PageData } = $props();
</script>

<svelte:head>
  <title>Papers | OpenDiagnostics</title>
  <meta
    name="description"
    content="Our conference drafts, and the published work behind every OpenDiagnostics model, with our test results beside the results it reports."
  />
</svelte:head>

<header class="border-b border-border pb-8">
  <h1 class="text-[28px] leading-tight font-semibold tracking-[-0.02em]">Papers</h1>
  <p class="mt-2 max-w-2xl text-[14px] leading-relaxed text-foreground-muted">
    Our own papers, and the published work each model on this site was trained from.
  </p>
</header>

<section aria-labelledby="our-papers" class="pt-10">
  <h2 id="our-papers" class="text-[20px] leading-snug font-semibold tracking-[-0.015em]">
    Our papers
  </h2>
  <p class="mt-1.5 max-w-2xl text-[14px] leading-relaxed text-foreground-muted">
    Drafts in IEEE conference format, on results that beat every published value we could source.
    Every number in a paper comes from its runs' public files.
  </p>

  {#if data.papers.length === 0}
    <p class="mt-6 rounded-[var(--radius-lg)] bg-secondary px-4 py-6 text-foreground-muted">
      No papers yet. A paper appears here once its draft is added to the repository's papers folder.
    </p>
  {:else}
    <ul class="divide-y divide-border">
      {#each data.papers as paper (paper.name)}
        <li class="grid gap-6 py-8 sm:grid-cols-[minmax(0,1fr)_10rem] sm:gap-10">
          <article>
            <h3 class="text-[18px] leading-snug font-semibold tracking-[-0.01em] text-balance">
              {paper.title}
            </h3>
            <p class="mt-2 text-[14px] leading-relaxed text-foreground-muted">
              {paper.description}
            </p>
            <p class="mt-3 text-[13px]">
              <a
                href="/models/{paper.project}"
                class="text-primary underline-offset-4 hover:underline"
              >
                Try the model
              </a>
              <span class="mx-2 text-border-strong" aria-hidden="true">|</span>
              <a
                href="/papers/{paper.name}/paper.pdf"
                target="_blank"
                rel="noopener"
                class="text-primary underline-offset-4 hover:underline"
              >
                Read the PDF
              </a>
            </p>
          </article>
          <a
            href="/papers/{paper.name}/paper.pdf"
            target="_blank"
            rel="noopener"
            aria-label="Open {paper.title} as a PDF in a new tab"
            class="group block w-40 justify-self-start sm:justify-self-end"
          >
            <img
              src="/papers/{paper.name}/preview.png"
              alt=""
              width="320"
              height="414"
              loading="lazy"
              class="w-full rounded-[var(--radius-md)] bg-white shadow-[var(--elevation-control)] transition-[box-shadow,translate] duration-200 ease-[var(--ease-out)] group-hover:-translate-y-0.5 group-hover:shadow-[var(--elevation-float)]"
            />
            <span
              class="mt-2 block text-center text-[12px] text-foreground-muted group-hover:text-foreground"
            >
              Open PDF
            </span>
          </a>
        </li>
      {/each}
    </ul>
  {/if}
</section>

<section aria-labelledby="replicated-work" class="border-t border-border pt-10">
  <h2 id="replicated-work" class="text-[20px] leading-snug font-semibold tracking-[-0.015em]">
    Replicated work
  </h2>
  <p class="mt-1.5 max-w-2xl text-[14px] leading-relaxed text-foreground-muted">
    Every model on this site follows published work: a network, a training recipe, an evaluation
    protocol, a dataset. Each entry cites the work and says what we took from it. Where the work
    reports a result on the same benchmark, our served model's test result sits beside it, with any
    difference in protocol.
  </p>

  <div class="mt-6">
    {#if data.replications === null}
      <p class="rounded-[var(--radius-lg)] bg-secondary px-4 py-6 text-foreground-muted">
        The model list is unavailable right now, so this section can't say which models are served.
        Reload the page in a minute.
      </p>
    {:else if data.replications.length === 0}
      <p class="rounded-[var(--radius-lg)] bg-secondary px-4 py-6 text-foreground-muted">
        No served model lists its methods yet. A model appears here once it is published and its
        project's method.yaml cites the work it follows.
      </p>
    {:else}
      <ReplicatedWork replications={data.replications} />
    {/if}
  </div>
</section>
