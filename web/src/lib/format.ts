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
  auroc: 'Test AUROC',
  map_50: 'Test mAP@0.5',
  cpm: 'Test CPM',
  dice: 'Test Dice',
};

export function formatMetric(metric: ModelSummary['testMetric']): { name: string; value: string } {
  if (metric === null) return { name: 'Test metric', value: 'Not measured' };
  return {
    name: METRIC_NAMES[metric.name] ?? `Test ${metric.name}`,
    value: metric.value.toFixed(3),
  };
}

export type DatasetCredit = Pick<ModelSummary, 'dataset' | 'license' | 'citation'>;

export function datasetCredits(models: ModelSummary[]): DatasetCredit[] {
  const byDataset = new Map<string, DatasetCredit>();
  for (const { dataset, license, citation } of models) {
    if (!byDataset.has(dataset)) byDataset.set(dataset, { dataset, license, citation });
  }
  return [...byDataset.values()];
}
