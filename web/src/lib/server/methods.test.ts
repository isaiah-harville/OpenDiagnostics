import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parse } from 'yaml';
import { type ModelSummary, modelSummarySchema } from '#lib/contract.ts';
import { modelsJson } from '../../../tests/fixtures.ts';
import {
  baselinesSchema,
  listReplications,
  methodSchema,
  referenceSchema,
  referencesSchema,
  resolve,
} from './methods.ts';

const REFERENCES = `
yang2023medmnist:
  authors: [Yang J, Shi R, Wei D]
  et_al: true
  title: MedMNIST v2
  venue: Scientific Data 10, 41
  year: 2023
  url: https://doi.org/10.1038/s41597-022-01721-8
he2016resnet:
  authors: [He K, Zhang X, Ren S, Sun J]
  title: Deep Residual Learning for Image Recognition
  venue: CVPR
  year: 2016
  url: https://doi.org/10.1109/CVPR.2016.90
`;

const METHOD = `
follows:
- cite: he2016resnet
  role: architecture
  took: The ResNet-18 layout.
- cite: yang2023medmnist
  role: protocol
  took: The official split.
  result:
    baseline: ResNet-18 + 3D (28³)
    metric: auroc
    difference: They use 28³ volumes; we use 64³.
`;

const BASELINES = `
benchmark: SynapseMNIST3D, official test split
protocol: Test AUROC.
baselines:
- method: ResNet-18 + 3D (28³)
  metrics: {auroc: 0.82, accuracy: 0.745}
  source: Yang et al., Scientific Data 10:41 (2023), Table 4
  url: https://doi.org/10.1038/s41597-022-01721-8
`;

const served = (overrides: Partial<ModelSummary> = {}): ModelSummary => ({
  ...modelSummarySchema.parse(modelsJson.find((m) => m.id === 'synapsemnist3d-resnet18')),
  testMetrics: { auroc: { value: 0.91, lower: 0.88, upper: 0.94 } },
  ...overrides,
});

async function modelsDir() {
  const dir = await mkdtemp(join(tmpdir(), 'models-'));
  await writeFile(join(dir, 'references.yaml'), REFERENCES);
  await mkdir(join(dir, 'synapsemnist3d-resnet18'));
  await writeFile(join(dir, 'synapsemnist3d-resnet18', 'method.yaml'), METHOD);
  await writeFile(join(dir, 'synapsemnist3d-resnet18', 'baselines.yaml'), BASELINES);
  return dir;
}

const reference = {
  authors: ['Doe J'],
  title: 'A study',
  venue: 'A journal',
  year: 2024,
  url: 'https://arxiv.org/abs/1802.04712',
};

describe('method schemas', () => {
  it('accepts a citation with a DOI or arXiv URL', () => {
    expect(referenceSchema.parse(reference)).toEqual({ ...reference, etAl: false });
    expect(
      referenceSchema.safeParse({ ...reference, url: 'https://doi.org/10.1038/nmeth.2083' })
        .success,
    ).toBe(true);
  });

  it('rejects a citation without authors, a numeric year, or a DOI or arXiv URL', () => {
    for (const change of [
      { authors: [] },
      { year: '2024' },
      { url: 'https://example.org/paper' },
      { doi: '10.1/x' },
    ]) {
      expect(referenceSchema.safeParse({ ...reference, ...change }).success).toBe(false);
    }
  });

  it('rejects an unknown role or field in method.yaml', () => {
    const entry = { cite: 'a', role: 'architecture', took: 'The network.' };
    expect(methodSchema.safeParse({ follows: [entry] }).success).toBe(true);
    expect(methodSchema.safeParse({ follows: [{ ...entry, role: 'inspiration' }] }).success).toBe(
      false,
    );
    expect(methodSchema.safeParse({ follows: [{ ...entry, year: 2020 }] }).success).toBe(false);
    expect(methodSchema.safeParse({ follows: [] }).success).toBe(false);
  });
});

describe('resolve', () => {
  const references = referencesSchema.parse(parse(REFERENCES));
  const method = methodSchema.parse(parse(METHOD));
  const baselines = baselinesSchema.parse(parse(BASELINES));

  it("puts our served run's number beside the result the work reports", () => {
    const { works, benchmark, category } = resolve(served(), method, references, baselines);
    expect(benchmark).toBe('SynapseMNIST3D, official test split');
    expect(category).toBe('Pathology and microscopy');
    expect(works.map((w) => [w.role, w.reference.title])).toEqual([
      ['architecture', 'Deep Residual Learning for Image Recognition'],
      ['protocol', 'MedMNIST v2'],
    ]);
    expect(works[1]?.result).toEqual({
      method: 'ResNet-18 + 3D (28³)',
      source: 'Yang et al., Scientific Data 10:41 (2023), Table 4',
      url: 'https://doi.org/10.1038/s41597-022-01721-8',
      metric: 'auroc',
      theirs: 0.82,
      ours: { value: 0.91, lower: 0.88, upper: 0.94 },
      difference: 'They use 28³ volumes; we use 64³.',
    });
  });

  it('shows no number of ours when the served run lacks the metric', () => {
    const { works } = resolve(served({ testMetrics: {} }), method, references, baselines);
    expect(works[1]?.result?.ours).toBeNull();
  });

  it('refuses a citation missing from references.yaml or a result missing from baselines.yaml', () => {
    expect(() => resolve(served(), method, {}, baselines)).toThrow(/not in references.yaml/);
    const empty = baselinesSchema.parse({ benchmark: 'b', protocol: 'p' });
    expect(() => resolve(served(), method, references, empty)).toThrow(/baselines.yaml does not/);
  });
});

describe('listReplications', () => {
  it('lists the served models that have a method.yaml, in the order the API sends them', async () => {
    const other = served({ id: 'pneumoniamnist-convnext' });
    const replications = await listReplications(await modelsDir(), [other, served()]);
    expect(replications.map((r) => r.model.id)).toEqual(['synapsemnist3d-resnet18']);
  });

  it('lists nothing when the models folder has no references.yaml', async () => {
    expect(await listReplications(join(tmpdir(), 'no-such-models-folder'), [served()])).toEqual([]);
  });
});

const root = join(import.meta.dirname, '../../../../models');

// The image build copies only web/, so the repository's models folder is checked in CI alone.
describe.skipIf(!existsSync(root))("the repository's models folder", () => {
  it('has a method.yaml that resolves for every project with one', async () => {
    const references = referencesSchema.parse(
      parse(await readFile(join(root, 'references.yaml'), 'utf8')),
    );
    const projects = (await readdir(root, { withFileTypes: true }))
      .filter((entry) => entry.isDirectory() && !entry.name.startsWith('_'))
      .map((entry) => entry.name);
    let checked = 0;
    for (const name of projects) {
      const methodText = await readFile(join(root, name, 'method.yaml'), 'utf8').catch(() => null);
      if (methodText === null) continue;
      const baselines = baselinesSchema.parse(
        parse(await readFile(join(root, name, 'baselines.yaml'), 'utf8')),
      );
      resolve(served({ id: name }), methodSchema.parse(parse(methodText)), references, baselines);
      checked += 1;
    }
    expect(checked).toBeGreaterThan(20);
  });
});
