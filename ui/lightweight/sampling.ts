// Only explicit, valid sampling overrides can seed a new chat. Browser storage
// and imported conversations may also contain unrelated or obsolete fields.
export const samplingKeys = ["temperature", "top_p", "top_k", "min_p", "seed"];

export function validSample(key: string, value: number) {
  if (!Number.isFinite(value)) return false;
  if (key === "seed") return Number.isSafeInteger(value);
  if (value < 0) return false;
  if (key === "temperature") return value <= 10;
  if (key === "top_k") return Number.isSafeInteger(value);
  return (key === "min_p" || key === "top_p") && value <= 1;
}

export function samplingOnly(values: unknown): Record<string, number> {
  const result: Record<string, number> = {};
  if (!values || typeof values !== "object" || Array.isArray(values)) return result;
  for (const key of samplingKeys) {
    const value = (values as Record<string, unknown>)[key];
    if (typeof value === "number" && validSample(key, value)) result[key] = value;
  }
  return result;
}
