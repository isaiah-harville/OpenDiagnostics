import { z } from 'zod';
import {
  type DemoSample,
  demoSampleSchema,
  type ModelSummary,
  modelSummarySchema,
  type Prediction,
  predictionSchema,
} from '#lib/contract.ts';

// Cloudflare drops a request after 100 s, so give up before; the service stops at 90 s too.
const API_TIMEOUT_MS = 95_000;

const errorBody = z.object({ detail: z.string().max(500) });

// The service's error detail is its own text about the request (never upload contents), so
// it can be shown to the person who sent the file.
async function detailOf(response: Response): Promise<string | null> {
  try {
    const parsed = errorBody.safeParse(await response.json());
    return parsed.success ? parsed.data.detail : null;
  } catch {
    return null;
  }
}

export class ApiError extends Error {
  override name = 'ApiError';
  constructor(
    message: string,
    readonly status: number | null,
    options?: ErrorOptions,
    readonly detail: string | null = null,
  ) {
    super(message, options);
  }
}

export type ApiClient = ReturnType<typeof createApiClient>;

export function createApiClient({
  baseUrl,
  fetch,
}: {
  baseUrl: string;
  fetch: typeof globalThis.fetch;
}) {
  async function request(path: string, init?: RequestInit): Promise<Response> {
    let response: Response;
    try {
      response = await fetch(`${baseUrl}${path}`, {
        ...init,
        signal: AbortSignal.timeout(API_TIMEOUT_MS),
      });
    } catch (cause) {
      throw new ApiError(`The inference service at ${baseUrl} did not answer ${path}.`, null, {
        cause,
      });
    }
    if (!response.ok) {
      throw new ApiError(
        `The inference service answered ${path} with ${response.status}.`,
        response.status,
        undefined,
        await detailOf(response),
      );
    }
    return response;
  }

  async function json<T extends z.ZodType>(schema: T, path: string, init?: RequestInit) {
    const response = await request(path, init);
    const result = schema.safeParse(await response.json());
    if (!result.success) {
      throw new ApiError(
        `The inference service answered ${path} with JSON that does not match deploy/api.md: ${z.prettifyError(result.error)}`,
        response.status,
      );
    }
    return result.data;
  }

  const model = (id: string) => `/models/${encodeURIComponent(id)}`;
  const sample = (id: string, sampleId: string) =>
    `${model(id)}/demo/${encodeURIComponent(sampleId)}`;

  return {
    listModels: (): Promise<ModelSummary[]> => json(z.array(modelSummarySchema), '/models'),

    listDemos: (id: string): Promise<DemoSample[]> =>
      json(z.array(demoSampleSchema), `${model(id)}/demo`),

    demoImage: (id: string, sampleId: string): Promise<Response> =>
      request(`${sample(id, sampleId)}.png`),

    predictDemo: (id: string, sampleId: string): Promise<Prediction> =>
      json(predictionSchema, '/predict', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: id, sample_id: sampleId }),
      }),

    predictUpload: (id: string, file: File): Promise<Prediction> => {
      const body = new FormData();
      body.set('model', id);
      body.set('file', file, 'upload');
      return json(predictionSchema, '/predict', { method: 'POST', body });
    },
  };
}
