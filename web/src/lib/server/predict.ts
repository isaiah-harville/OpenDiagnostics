import { error, fail } from '@sveltejs/kit';
import { type Accepts, checkUpload, formatList } from '#lib/upload.ts';
import { type ApiClient, ApiError } from './api.ts';

type Deps = { api: ApiClient; modelId: string; request: Request };

export type PredictFailure = { source: 'demo' | 'upload'; message: string };

export async function predictDemo({ api, modelId, request }: Deps) {
  const form = await request.formData();
  const sampleId = form.get('sample_id');
  if (typeof sampleId !== 'string' || sampleId === '') {
    return fail(400, { source: 'demo', message: 'Pick a demo image.' } satisfies PredictFailure);
  }
  try {
    return {
      source: 'demo' as const,
      sampleId,
      prediction: await api.predictDemo(modelId, sampleId),
    };
  } catch (cause) {
    return failure('demo', cause);
  }
}

export async function predictUpload({
  allowUploads,
  api,
  modelId,
  request,
  accepts,
}: Deps & { allowUploads: boolean; accepts: Accepts }) {
  if (!allowUploads) error(404, 'Uploads are not available on this site.');
  const form = await request.formData();
  if (form.get('consent') !== 'yes') {
    return fail(400, {
      source: 'upload',
      message: CONSENT_REQUIRED,
    } satisfies PredictFailure);
  }
  const file = form.get('file');
  if (!(file instanceof File)) {
    return fail(400, {
      source: 'upload',
      message: 'Choose a file to upload.',
    } satisfies PredictFailure);
  }
  const check = checkUpload(file, accepts);
  if (!check.ok) {
    return fail(check.status, {
      source: 'upload',
      message: check.message,
    } satisfies PredictFailure);
  }
  try {
    return {
      source: 'upload' as const,
      sampleId: null,
      prediction: await api.predictUpload(modelId, file),
    };
  } catch (cause) {
    return failure('upload', cause, accepts);
  }
}

export const CONSENT_REQUIRED =
  'Confirm that the image has no identifiers, that you have the right to share it, and that the result is not medical advice.';

function failure(source: PredictFailure['source'], cause: unknown, accepts?: Accepts) {
  if (!(cause instanceof ApiError)) throw cause;
  switch (cause.status) {
    case 404:
      error(404, 'That model or demo image does not exist.');
      break;
    case 413:
    case 415:
    case 422:
      return fail(cause.status, {
        source,
        message: uploadMessage(cause, accepts),
      } satisfies PredictFailure);
    case 504:
      return fail(504, {
        source,
        message:
          'The model took longer than 90 seconds and was stopped. Large 3D scans can take that long on our CPUs; try a smaller or cropped volume.',
      } satisfies PredictFailure);
  }
  console.error(`${cause.name}: ${cause.message}`);
  return fail(502, {
    source,
    message: 'The model service is not responding. Try again in a minute.',
  } satisfies PredictFailure);
}

function uploadMessage(cause: ApiError, accepts?: Accepts): string {
  const detail = cause.detail
    ? `${cause.detail.charAt(0).toUpperCase()}${cause.detail.slice(1)}.`
    : '';
  const formats = accepts ? ` This model reads ${formatList(accepts)}.` : '';
  if (cause.status === 413) return `The file is too large. ${detail}`.trim();
  if (cause.status === 415) return `The file is not a format we read.${formats}`;
  return `The file could not be read. ${detail}${formats}`.trim();
}
