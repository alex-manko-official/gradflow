// Prefer the current save, including an intentionally empty library. Older
// records stay intact. The next edit writes the updated data to the new key.
export function readStudioStorage(key: string) {
  return localStorage.getItem(key) ?? localStorage.getItem(key.replace(/^eidovel:/, 'gradflow:'));
}
