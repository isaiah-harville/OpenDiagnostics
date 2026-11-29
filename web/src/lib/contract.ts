import { z } from 'zod';

const labelMode = z.enum(['binary', 'multiclass', 'multilabel', 'detection', 'segmentation']);
const classLabelMode = z.enum(['binary', 'multiclass', 'multilabel']);
const task = z.enum(['classification', 'detection', 'segmentation', 'slide']);

const pngDataUrl = z
  .string()
  .regex(/^data:image\/png;base64,[A-Za-z0-9+/]+={0,2}$/, 'expected a base64 PNG data URL');

const interval = z.object({ value: z.number(), lower: z.number(), upper: z.number() });

export const UPLOAD_FORMATS = [
  'PNG',
  'JPEG',
  'TIFF',
  'DICOM',
  'NIfTI',
  'DICOM series (.zip)',
  'MetaImage (.zip)',
  '.npy',
] as const;

export const modelSummarySchema = z
  .object({
    id: z.string().min(1),
    task,
    scan_type: z.string(),
    modality: z.string(),
    category: z.string(),
    question: z.string(),
    label_mode: labelMode,
    classes: z.array(z.string()).min(1),
    input: z.object({
      channels: z.number().int().positive(),
      size: z.number().int().positive(),
      dims: z.union([z.literal(2), z.literal(3)]),
    }),
    accepts: z.object({
      formats: z.array(z.enum(UPLOAD_FORMATS)).min(1),
      max_bytes: z.number().int().positive(),
      note: z.string().nullable(),
    }),
    dataset: z.string(),
    license: z.string(),
    citation: z.string(),
    run_id: z.string(),
    test_auroc: interval.nullable(),
    test_metric: interval.extend({ name: z.string() }).nullable(),
    test_metrics: z.record(z.string(), interval).default({}),
    demo_count: z.number().int().nonnegative(),
    weights: z
      .object({
        url: z.url({ protocol: /^https$/ }),
        bytes: z.number().int().positive(),
        sha256: z.string().regex(/^[0-9a-f]{64}$/),
      })
      .nullable(),
  })
  .transform((m) => ({
    id: m.id,
    task: m.task,
    scanType: m.scan_type,
    modality: m.modality,
    category: m.category,
    question: m.question,
    labelMode: m.label_mode,
    classes: m.classes,
    inputSize: m.input.size,
    inputDims: m.input.dims,
    accepts: { formats: m.accepts.formats, maxBytes: m.accepts.max_bytes, note: m.accepts.note },
    dataset: m.dataset,
    license: m.license,
    citation: m.citation,
    runId: m.run_id,
    testAuroc: m.test_auroc,
    testMetric: m.test_metric,
    testMetrics: m.test_metrics,
    demoCount: m.demo_count,
    weights: m.weights,
  }));

export const demoSampleSchema = z
  .object({
    sample_id: z.string().min(1),
    truth: z.string(),
    image_url: z.string(),
    precomputed: z.boolean(),
  })
  .transform((s) => ({ sampleId: s.sample_id, truth: s.truth, precomputed: s.precomputed }));

const box = z.object({
  label: z.string(),
  score: z.number().min(0).max(1),
  x1: z.number(),
  y1: z.number(),
  x2: z.number(),
  y2: z.number(),
  first_slice: z.number().int().nonnegative().optional(),
  last_slice: z.number().int().nonnegative().optional(),
  world_mm: z.array(z.number()).length(6).optional(),
});

export const predictionSchema = z
  .object({
    model: z.string(),
    task,
    image: z.object({
      input_png: pngDataUrl,
      overlay_png: pngDataUrl.nullable(),
      width: z.number().int().positive(),
      height: z.number().int().positive(),
    }),
    slices: z
      .object({
        input: z.array(pngDataUrl).min(1),
        overlay: z.array(pngDataUrl).nullable(),
        start: z.number().int().nonnegative().optional(),
      })
      .refine(
        (s) => s.overlay === null || s.overlay.length === s.input.length,
        'slice counts must match',
      )
      .nullable(),
    classification: z
      .object({
        label_mode: classLabelMode,
        probabilities: z
          .array(z.object({ class: z.string(), probability: z.number().min(0).max(1) }))
          .min(1),
        predicted: z.array(z.string()),
        threshold: z.number().nullable(),
      })
      .nullable(),
    boxes: z.array(box).nullable(),
    segments: z
      .array(
        z.object({
          class: z.string(),
          color: z.string().regex(/^#[0-9a-f]{6}$/),
          voxels: z.number().int().positive(),
          volume_ml: z.number().nonnegative(),
        }),
      )
      .nullable(),
    precomputed: z.boolean(),
    notes: z.array(z.string()),
    truth: z.string().nullable(),
    disclaimer: z.string(),
    latency_ms: z.number().nonnegative(),
  })
  .transform((p) => ({
    model: p.model,
    task: p.task,
    image: {
      inputPng: p.image.input_png,
      overlayPng: p.image.overlay_png,
      width: p.image.width,
      height: p.image.height,
    },
    slices: p.slices && {
      input: p.slices.input,
      overlay: p.slices.overlay,
      start: p.slices.start ?? Math.floor(p.slices.input.length / 2),
    },
    classification: p.classification && {
      labelMode: p.classification.label_mode,
      probabilities: p.classification.probabilities
        .map((c) => ({ label: c.class, probability: c.probability }))
        .toSorted((a, b) => b.probability - a.probability),
      predicted: p.classification.predicted,
      threshold: p.classification.threshold,
    },
    boxes:
      p.boxes?.map((b) => ({
        label: b.label,
        score: b.score,
        x1: b.x1,
        y1: b.y1,
        x2: b.x2,
        y2: b.y2,
        slices:
          b.first_slice === undefined
            ? null
            : { first: b.first_slice, last: b.last_slice ?? b.first_slice },
        worldMm: b.world_mm ?? null,
      })) ?? null,
    segments:
      p.segments?.map((s) => ({
        label: s.class,
        color: s.color,
        voxels: s.voxels,
        volumeMl: s.volume_ml,
      })) ?? null,
    precomputed: p.precomputed,
    notes: p.notes,
    truth: p.truth,
    disclaimer: p.disclaimer,
    latencyMs: p.latency_ms,
  }));

export type ModelSummary = z.output<typeof modelSummarySchema>;
export type DemoSample = z.output<typeof demoSampleSchema>;
export type Prediction = z.output<typeof predictionSchema>;
export type Box = NonNullable<Prediction['boxes']>[number];
export type UploadFormat = (typeof UPLOAD_FORMATS)[number];
