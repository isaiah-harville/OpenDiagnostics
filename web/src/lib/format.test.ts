import { describe, expect, it } from 'vitest';
import { formatBytes, formatMetric, verdict } from './format.ts';

describe('verdict', () => {
  it('is unknown for uploads, which have no ground truth', () => {
    expect(verdict({ labelMode: 'binary', predicted: ['pneumonia'] }, null)).toBe('unknown');
  });

  it('matches a single class exactly, even one with a comma in its name', () => {
    const classification = { labelMode: 'binary' as const, predicted: ['normal, benign'] };
    expect(verdict(classification, 'normal, benign')).toBe('correct');
    expect(verdict(classification, 'malignant')).toBe('wrong');
  });

  it('compares multilabel findings as sets', () => {
    const multilabel = { labelMode: 'multilabel' as const };
    expect(verdict({ ...multilabel, predicted: ['effusion', 'mass'] }, 'mass, effusion')).toBe(
      'correct',
    );
    expect(verdict({ ...multilabel, predicted: ['mass'] }, 'mass, effusion')).toBe('wrong');
  });
});

describe('formatMetric', () => {
  it('names each task headline metric and says when there is none', () => {
    const interval = { value: 0.8123, lower: 0.8, upper: 0.82 };
    expect(formatMetric({ name: 'dice', ...interval })).toEqual({
      name: 'Test Dice',
      value: '0.812',
    });
    expect(formatMetric({ name: 'cpm', ...interval }).name).toBe('Test CPM');
    expect(formatMetric(null)).toEqual({ name: 'Test metric', value: 'Not measured' });
  });
});

describe('formatBytes', () => {
  it('shows checkpoints in whole megabytes', () => {
    expect(formatBytes(200_123_456)).toBe('200 MB');
    expect(formatBytes(4_200)).toBe('5 kB');
  });
});
