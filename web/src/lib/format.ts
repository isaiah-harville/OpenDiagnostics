import type { ModelSummary, Prediction } from '#lib/contract.ts';

export function formatPercent(probability: number): string {
  return `${(probability * 100).toFixed(1)}%`;
}

export function formatLatency(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

export function formatBytes(bytes: number): string {
  return bytes < 1e6 ? `${Math.ceil(bytes / 1e3)} kB` : `${Math.round(bytes / 1e6)} MB`;
}

export function formatLabel(label: string): string {
  const spaced = label.replaceAll('_', ' ');
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

export type Verdict = 'correct' | 'wrong' | 'unknown';

type Classification = NonNullable<Prediction['classification']>;

export function verdict(
  classification: Pick<Classification, 'labelMode' | 'predicted'>,
  truth: string | null,
): Verdict {
  if (truth === null) return 'unknown';
  const { labelMode, predicted } = classification;
  if (labelMode !== 'multilabel') {
    return predicted.length === 1 && predicted[0] === truth ? 'correct' : 'wrong';
  }
  // The API joins a multilabel truth with ", "; ChestMNIST's labels contain no commas.
  const expected = new Set(truth.split(', ').filter(Boolean));
  const same = predicted.length === expected.size && predicted.every((p) => expected.has(p));
  return same ? 'correct' : 'wrong';
}

export const OVERLAY: Record<
  Prediction['task'],
  { name: string; alt: string; explanation: string }
> = {
  classification: {
    name: 'attribution',
    alt: 'an attribution map; brighter regions influenced the top prediction more',
    explanation:
      'The attribution map shows the pixels or voxels that most influenced the top prediction, by Integrated Gradients. It is not evidence that the model uses clinically relevant features.',
  },
  detection: {
    name: 'boxes',
    alt: "the detector's boxes and scores",
    explanation:
      'Each box is a region the detector scored as a finding; the score is not a calibrated probability.',
  },
  segmentation: {
    name: 'segmentation',
    alt: 'the predicted structures in colour',
    explanation:
      'Colours mark the structure the model assigned to each voxel, after resampling to its voxel size. Volumes are measured on that grid.',
  },
  slide: {
    name: 'attention',
    alt: "each tile's attention weight; brighter tiles weighed more in the score",
    explanation:
      'The heat map shows how much each tissue tile weighed in the score (attention-based multiple-instance learning). It is not a tumour outline.',
  },
};

const METRIC_NAMES: Record<string, string> = {
  auroc: 'AUROC',
  map_50: 'mAP@0.5',
  cpm: 'CPM',
  dice: 'Dice',
  accuracy: 'accuracy',
  balanced_accuracy: 'balanced accuracy',
};

export function metricName(name: string): string {
  return METRIC_NAMES[name] ?? name;
}

export function formatMetric(metric: ModelSummary['testMetric']): { name: string; value: string } {
  if (metric === null) return { name: 'Test metric', value: 'Not measured' };
  return { name: `Test ${metricName(metric.name)}`, value: metric.value.toFixed(3) };
}

export function asSentence(text: string): string {
  return /[.?!]$/.test(text) ? text : `${text}.`;
}

export function formatAuthors({ authors, etAl }: { authors: string[]; etAl: boolean }): string {
  return etAl ? `${authors.join(', ')}, et al.` : `${authors.join(', ')}.`;
}

export function formatIdentifier(url: string): string {
  if (url.startsWith('https://doi.org/')) return `doi:${url.slice('https://doi.org/'.length)}`;
  return `arXiv:${url.slice('https://arxiv.org/abs/'.length)}`;
}

export type Interval = { value: number; lower: number; upper: number };

export function formatInterval({ lower, upper }: Interval): string {
  return `${lower.toFixed(3)} to ${upper.toFixed(3)}`;
}

/** Where a published value sits against our 95% interval. Neutral: for some metrics lower
 * is better. */
export function placement(theirs: number, ours: Interval): 'above' | 'inside' | 'below' {
  if (theirs > ours.upper) return 'above';
  if (theirs < ours.lower) return 'below';
  return 'inside';
}

export type DatasetCredit = Pick<ModelSummary, 'dataset' | 'license' | 'citation'>;

export function datasetCredits(models: ModelSummary[]): DatasetCredit[] {
  const byDataset = new Map<string, DatasetCredit>();
  for (const { dataset, license, citation } of models) {
    if (!byDataset.has(dataset)) byDataset.set(dataset, { dataset, license, citation });
  }
  return [...byDataset.values()];
}
