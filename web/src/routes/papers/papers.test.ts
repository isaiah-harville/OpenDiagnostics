import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import type { Replication } from '#lib/server/methods.ts';
import Papers from './+page.svelte';

const paper = {
  name: 'tissuemnist',
  title: 'ConvNeXt on TissueMNIST',
  description: 'What it shows.',
  project: 'tissuemnist-convnext',
  run: 'r1',
};

const medmnist = {
  authors: ['Yang J', 'Shi R', 'Wei D'],
  etAl: true,
  title: 'MedMNIST v2 - A large-scale lightweight benchmark',
  venue: 'Scientific Data 10, 41',
  year: 2023,
  url: 'https://doi.org/10.1038/s41597-022-01721-8',
};

const replication: Replication = {
  category: 'Pathology and microscopy',
  model: { id: 'tissuemnist-convnext', scanType: 'Kidney cortex cells', question: 'Which cell?' },
  benchmark: 'TissueMNIST, official test split',
  works: [
    {
      role: 'architecture',
      took: 'The ConvNeXt-S network.',
      reference: {
        authors: ['Liu Z', 'Mao H'],
        etAl: false,
        title: 'A ConvNet for the 2020s',
        venue: 'CVPR',
        year: 2022,
        url: 'https://arxiv.org/abs/2201.03545',
      },
      result: null,
    },
    {
      role: 'protocol',
      took: 'The official split.',
      reference: medmnist,
      result: {
        method: 'ResNet-18 (28 upscaled to 224)',
        source: 'Yang et al., Scientific Data 10:41 (2023), Table 3',
        url: 'https://doi.org/10.1038/s41597-022-01721-8',
        metric: 'auroc',
        theirs: 0.933,
        ours: { value: 0.964, lower: 0.9625, upper: 0.9655 },
        difference: 'They upscale 28 px images to 224 px.',
      },
    },
  ],
};

function page(data: { papers?: (typeof paper)[]; replications: Replication[] | null }) {
  const props = {
    data: {
      catalog: { kind: 'unavailable' as const },
      allowUploads: true,
      papers: data.papers ?? [paper],
      replications: data.replications,
    },
  };
  return render(Papers, { props }).body;
}

describe('/papers', () => {
  it('lists our papers and, separately, the work each served model replicates', () => {
    const body = page({ replications: [replication] });
    expect(body).toContain('id="our-papers"');
    expect(body).toContain('ConvNeXt on TissueMNIST');
    expect(body).toContain('id="replicated-work"');
    expect(body.indexOf('ConvNeXt on TissueMNIST')).toBeLessThan(
      body.indexOf('Kidney cortex cells'),
    );
  });

  it('cites each work in full and says what was taken from it', () => {
    const body = page({ replications: [replication] });
    expect(body).toContain('Yang J, Shi R, Wei D, et al.');
    expect(body).toContain('MedMNIST v2 - A large-scale lightweight benchmark.');
    expect(body).toContain('Scientific Data 10, 41 (2023).');
    expect(body).toContain('href="https://doi.org/10.1038/s41597-022-01721-8"');
    expect(body).toContain('doi:10.1038/s41597-022-01721-8');
    expect(body).toContain('arXiv:2201.03545');
    expect(body).toContain('The official split.');
    expect(body).toContain('href="/models/tissuemnist-convnext"');
  });

  it('puts our test result beside the reported one, with the protocol difference', () => {
    const body = page({ replications: [replication] });
    expect(body).toContain('Ours, test AUROC');
    expect(body).toContain('0.964');
    expect(body).toContain('95% CI 0.963 to 0.966');
    expect(body).toContain('0.933');
    expect(body).toContain('below our 95% interval');
    expect(body).toContain('Reported for ResNet-18 (28 upscaled to 224), in');
    expect(body).toContain('They upscale 28 px images to 224 px.');
  });

  it('says when a result shares our protocol', () => {
    const [architecture, protocol] = replication.works;
    if (!architecture || !protocol?.result) throw new Error('fixture changed');
    const same = { ...protocol, result: { ...protocol.result, difference: '' } };
    const body = page({ replications: [{ ...replication, works: [architecture, same] }] });
    expect(body).toContain('Same benchmark and protocol as ours.');
  });

  it('explains an unavailable model list and an empty one instead of showing nothing', () => {
    expect(page({ replications: null })).toContain('The model list is unavailable right now');
    expect(page({ replications: [] })).toContain('No served model lists its methods yet.');
    expect(page({ papers: [], replications: [] })).toContain('No papers yet.');
  });
});
