import { describe, expect, it } from 'vitest';
import {
  asSentence,
  formatBytes,
  formatIdentifier,
  formatMetric,
  placement,
  verdict,
} from './format.ts';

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

describe('citations', () => {
  it('ends a title with one stop, keeping its own question mark', () => {
    expect(asSentence('A ConvNet for the 2020s')).toBe('A ConvNet for the 2020s.');
    expect(asSentence('Is the Problem Solved?')).toBe('Is the Problem Solved?');
  });

  it('names a DOI or arXiv identifier from its URL', () => {
    expect(formatIdentifier('https://doi.org/10.1038/nmeth.2083')).toBe('doi:10.1038/nmeth.2083');
    expect(formatIdentifier('https://arxiv.org/abs/1802.04712')).toBe('arXiv:1802.04712');
  });

  it('places a published value against our interval', () => {
    const ours = { value: 0.9, lower: 0.88, upper: 0.92 };
    expect([0.95, 0.9, 0.85].map((theirs) => placement(theirs, ours))).toEqual([
      'above',
      'inside',
      'below',
    ]);
  });
});
