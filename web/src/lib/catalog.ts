export type CategoryGroup<T> = { category: string; models: T[] };

export function groupByCategory<T extends { category: string }>(models: T[]): CategoryGroup<T>[] {
  const groups = new Map<string, T[]>();
  for (const model of models) {
    groups.set(model.category, [...(groups.get(model.category) ?? []), model]);
  }
  return [...groups].map(([category, members]) => ({ category, models: members }));
}
