export const PNG_DATA_URL_STUB = 'data:image/png;base64,iVBORw0KGgo=';

const MB = 1024 * 1024;
const IMAGES = { formats: ['PNG', 'JPEG', 'TIFF', 'DICOM'], max_bytes: 95 * MB, note: null };
const VOLUMES = {
  formats: ['NIfTI', 'DICOM series (.zip)', 'MetaImage (.zip)'],
  max_bytes: 95 * MB,
  note: null,
};
const MEDMNIST = 'Yang, J. et al. MedMNIST v2. Scientific Data, 2023.';

function model<T extends { id: string; classes: string[] }>(fields: T) {
  return {
    task: 'classification',
    label_mode: 'binary',
    input: { channels: 1, size: 224, dims: 2 },
    accepts: IMAGES,
    license: 'CC BY 4.0',
    citation: MEDMNIST,
    run_id: '20261127-031500-abcd1234',
    test_auroc: null,
    test_metric: null,
    test_metrics: {},
    demo_count: 0,
    weights: null,
    ...fields,
  };
}

const auroc = { value: 0.97, lower: 0.96, upper: 0.98 };

export const modelsJson = [
  model({
    id: 'pneumoniamnist-convnext',
    scan_type: 'Pediatric chest X-ray',
    modality: 'X-ray',
    category: 'X-ray and mammography',
    question: 'Pneumonia or normal?',
    classes: ['normal', 'pneumonia'],
    dataset: 'PneumoniaMNIST (MedMNIST v2)',
    test_auroc: auroc,
    test_metric: { name: 'auroc', ...auroc },
    test_metrics: { auroc },
    demo_count: 4,
    weights: {
      url: 'https://diagnostics.harville.dev/opendiagnostics-weights/pneumoniamnist-convnext/20261127-031500-abcd1234/checkpoint.ckpt',
      bytes: 200_123_456,
      sha256: 'a'.repeat(64),
    },
  }),
  model({
    id: 'dermamnist-resnet',
    scan_type: 'Dermatoscope image',
    modality: 'Dermatoscopy',
    category: 'Skin',
    question: 'Which of 7 skin lesion types?',
    label_mode: 'multiclass',
    classes: [
      'actinic_keratosis',
      'basal_cell_carcinoma',
      'benign_keratosis',
      'dermatofibroma',
      'melanoma',
      'nevus',
      'vascular_lesion',
    ],
    input: { channels: 3, size: 224, dims: 2 },
    dataset: 'DermaMNIST (MedMNIST v2)',
    license: 'CC BY-NC 4.0',
  }),
  model({
    id: 'synapsemnist3d-resnet18',
    scan_type: 'Synapse electron microscopy volume',
    modality: 'Electron microscopy',
    category: 'Pathology and microscopy',
    question: 'Excitatory or inhibitory synapse?',
    classes: ['inhibitory synapse', 'excitatory synapse'],
    input: { channels: 1, size: 64, dims: 3 },
    accepts: { ...VOLUMES, formats: [...VOLUMES.formats, '.npy'] },
    dataset: 'synapsemnist3d (MedMNIST v2)',
    demo_count: 2,
  }),
  model({
    id: 'cbis-ddsm-fasterrcnn',
    task: 'detection',
    scan_type: 'Mammogram',
    modality: 'Mammography',
    category: 'X-ray and mammography',
    question: 'Where are the masses and calcifications?',
    label_mode: 'detection',
    classes: ['mass', 'calcification'],
    dataset: 'BoxManifestDataModule',
    license: 'CC BY 3.0',
    test_metric: { name: 'map_50', value: 0.41, lower: 0.37, upper: 0.45 },
  }),
  model({
    id: 'luna16-retinanet',
    task: 'detection',
    scan_type: 'Chest CT',
    modality: 'CT',
    category: 'CT and MRI',
    question: 'Where are the lung nodules?',
    label_mode: 'detection',
    classes: ['nodule'],
    input: { channels: 1, size: 224, dims: 3 },
    accepts: VOLUMES,
    dataset: 'VolumeManifestDataModule',
    test_metric: { name: 'cpm', value: 0.82, lower: 0.79, upper: 0.85 },
  }),
  model({
    id: 'msd-spleen-dynunet',
    task: 'segmentation',
    scan_type: 'Abdominal CT',
    modality: 'CT',
    category: 'CT and MRI',
    question: 'Where is the spleen?',
    label_mode: 'segmentation',
    classes: ['background', 'spleen'],
    input: { channels: 1, size: 224, dims: 3 },
    accepts: VOLUMES,
    dataset: 'NiftiSegmentationDataModule',
    test_metric: { name: 'dice', value: 0.95, lower: 0.93, upper: 0.96 },
    demo_count: 1,
  }),
  model({
    id: 'camelyon16-abmil',
    task: 'slide',
    scan_type: 'Lymph node slide region',
    modality: 'Histology (H&E)',
    category: 'Pathology and microscopy',
    question: 'Does the region contain metastatic tumour?',
    classes: ['normal', 'tumor'],
    input: { channels: 3, size: 224, dims: 2 },
    accepts: {
      formats: ['PNG', 'JPEG', 'TIFF'],
      max_bytes: 95 * MB,
      note: 'A region of a slide at about 0.5 micrometres a pixel, up to 8192 x 8192 pixels.',
    },
    dataset: 'Camelyon16DataModule',
    license: 'CC0-1.0',
  }),
];

export function demosJson(modelId: string) {
  const demo = (sampleId: string, truth: string, precomputed = false) => ({
    sample_id: sampleId,
    truth,
    image_url: `/models/${modelId}/demo/${sampleId}.png`,
    precomputed,
  });
  if (modelId === 'synapsemnist3d-resnet18') {
    return [demo('01', 'excitatory synapse'), demo('02', 'inhibitory synapse')];
  }
  if (modelId === 'msd-spleen-dynunet') return [demo('01', 'spleen', true)];
  if (modelId !== 'pneumoniamnist-convnext') return [];
  return ['01', '02', '03', '04'].map((id, i) => demo(id, i % 2 === 0 ? 'pneumonia' : 'normal'));
}

type Extra = Record<string, unknown>;

export function predictionJson({
  truth,
  inputPng = PNG_DATA_URL_STUB,
  overlayPng = PNG_DATA_URL_STUB,
  ...extra
}: { truth: string | null; inputPng?: string; overlayPng?: string | null } & Extra) {
  return {
    model: 'pneumoniamnist-convnext',
    task: 'classification',
    image: { input_png: inputPng, overlay_png: overlayPng, width: 224, height: 224 },
    slices: null,
    classification: {
      label_mode: 'binary',
      probabilities: [
        { class: 'normal', probability: 0.08 },
        { class: 'pneumonia', probability: 0.92 },
      ],
      predicted: ['pneumonia'],
      threshold: 0.41,
    },
    boxes: null,
    segments: null,
    precomputed: false,
    notes: [],
    truth,
    disclaimer: 'Research model, not a medical device. Not for diagnosis or treatment.',
    latency_ms: 840,
    ...extra,
  };
}
