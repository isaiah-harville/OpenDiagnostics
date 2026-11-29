import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { parse } from 'yaml';
import { z } from 'zod';
import type { ModelSummary } from '#lib/contract.ts';
import type { Interval } from '#lib/format.ts';

const citableUrl = /^https:\/\/(doi\.org\/10\.\d{4,9}\/\S+|arxiv\.org\/abs\/\d{4}\.\d{4,5})$/;

export const referenceSchema = z
  .strictObject({
    authors: z.array(z.string().min(1)).min(1),
    et_al: z.boolean().default(false),
    title: z.string().min(1),
    venue: z.string().min(1),
    year: z.number().int(),
    url: z.string().regex(citableUrl, 'expected a https://doi.org/ or https://arxiv.org/abs/ URL'),
  })
  .transform(({ et_al, ...reference }) => ({ ...reference, etAl: et_al }));

export const referencesSchema = z.record(z.string(), referenceSchema);

export const methodSchema = z.strictObject({
  follows: z
    .array(
      z.strictObject({
        cite: z.string().min(1),
        role: z.enum(['architecture', 'recipe', 'protocol', 'dataset']),
        took: z.string().min(1),
        result: z
          .strictObject({
            baseline: z.string().min(1),
            metric: z.string().min(1),
            difference: z.string().default(''),
          })
          .optional(),
      }),
    )
    .min(1),
});

export const baselinesSchema = z.strictObject({
  benchmark: z.string(),
  protocol: z.string(),
  baselines: z
    .array(
      z.strictObject({
        method: z.string(),
        metrics: z.record(z.string(), z.number()),
        source: z.string(),
        url: z.string(),
        notes: z.string().optional(),
      }),
    )
    .default([]),
});

export type Reference = z.output<typeof referenceSchema>;
type Method = z.output<typeof methodSchema>;
type Baselines = z.output<typeof baselinesSchema>;

export type PublishedResult = {
  method: string;
  source: string;
  url: string;
  metric: string;
  theirs: number;
  ours: Interval | null;
  difference: string;
};

export type Work = {
  role: Method['follows'][number]['role'];
  took: string;
  reference: Reference;
  result: PublishedResult | null;
};

export type Replication = {
  category: string;
  model: Pick<ModelSummary, 'id' | 'scanType' | 'question'>;
  benchmark: string;
  works: Work[];
};

/** Join a model's method entries to their citations, and each reported result to its
 * baselines row and our served run's number on the same metric. */
export function resolve(
  model: ModelSummary,
  method: Method,
  references: Record<string, Reference>,
  baselines: Baselines,
): Replication {
  const rows = new Map(baselines.baselines.map((row) => [row.method, row]));
  const works = method.follows.map(({ cite, role, took, result }): Work => {
    const reference = references[cite];
    if (reference === undefined) {
      throw new Error(`${model.id}/method.yaml cites "${cite}", which is not in references.yaml.`);
    }
    if (result === undefined) return { role, took, reference, result: null };
    const row = rows.get(result.baseline);
    const theirs = row?.metrics[result.metric];
    if (row === undefined || theirs === undefined) {
      throw new Error(
        `${model.id}/method.yaml compares with "${result.baseline}" on ${result.metric}, which baselines.yaml does not have.`,
      );
    }
    return {
      role,
      took,
      reference,
      result: {
        method: row.method,
        source: row.source,
        url: row.url,
        metric: result.metric,
        theirs,
        ours: model.testMetrics[result.metric] ?? null,
        difference: result.difference,
      },
    };
  });
  const { id, scanType, question, category } = model;
  return { category, model: { id, scanType, question }, benchmark: baselines.benchmark, works };
}

const NAME = /^[a-z0-9][a-z0-9-]*$/;

async function readYaml(path: string): Promise<unknown | null> {
  try {
    return parse(await readFile(path, 'utf8'));
  } catch (cause) {
    if ((cause as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw cause;
  }
}

/** The published works each served model follows, read from `dir` (the repository's
 * models folder), in the order the API lists the models. A model without a method.yaml is
 * left out. */
export async function listReplications(
  dir: string,
  models: ModelSummary[],
): Promise<Replication[]> {
  const registry = await readYaml(join(dir, 'references.yaml'));
  if (registry === null) return [];
  const references = referencesSchema.parse(registry);
  const replications: Replication[] = [];
  for (const model of models) {
    if (!NAME.test(model.id)) continue;
    const method = await readYaml(join(dir, model.id, 'method.yaml'));
    if (method === null) continue;
    const baselines = await readYaml(join(dir, model.id, 'baselines.yaml'));
    replications.push(
      resolve(
        model,
        methodSchema.parse(method),
        references,
        baselinesSchema.parse(baselines ?? { benchmark: '', protocol: '' }),
      ),
    );
  }
  return replications;
}
