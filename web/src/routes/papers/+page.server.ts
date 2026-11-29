import { listReplications } from '#lib/server/methods.ts';
import { listPapers } from '#lib/server/papers.ts';
import type { PageServerLoad } from './$types';

export const load: PageServerLoad = async ({ locals, parent }) => {
  const { catalog } = await parent();
  return {
    papers: await listPapers(locals.config.papersDir),
    replications:
      catalog.kind === 'ready'
        ? await listReplications(locals.config.modelsDir, catalog.models)
        : null,
  };
};
