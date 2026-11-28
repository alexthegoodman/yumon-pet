// Shared helpers for the procedural Gherkin generator (generate.mjs, creative.mjs, games.mjs).
// One seeded stream: call seed() once before generating.
function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
let rng = mulberry32(0);
export const seed = (s) => { rng = mulberry32(s); };
export const rand = () => rng();
export const int = (lo, hi) => lo + Math.floor(rand() * (hi - lo + 1));
export const pick = (xs) => xs[Math.floor(rand() * xs.length)];
export const chance = (p) => rand() < p;
export const shuffle = (xs) => { xs = [...xs]; for (let i = xs.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [xs[i], xs[j]] = [xs[j], xs[i]]; } return xs; };
export const two = (xs) => { const [a, b] = shuffle(xs); return [a, b ?? a]; };
export const cap = (s) => s[0].toUpperCase() + s.slice(1);
export const an = (w) => (/^[aeiou]/i.test(w) ? "an " : "a ") + w;
// Scenario: title [key, slots], given/when/then step lists, optional second When/Then phase.
export const sc = (title, given, when, then, when2, then2) => ({ title, given, when, then, when2, then2 });
// [key, slots] when cond, else nothing; spread into a step list.
export const maybe = (p, step) => (chance(p) ? [step] : []);
