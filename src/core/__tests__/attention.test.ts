import { describe, it, expect } from 'vitest';
import { computeAttentionMatrix, simpleTokenize, ATTENTION_ARCHETYPES } from '../attention';

describe('attention pattern generation', () => {
  it('produces a causal, row-stochastic matrix', () => {
    const { matrix } = computeAttentionMatrix(6, 0, 0, 4);
    expect(matrix).toHaveLength(6);
    matrix.forEach((row, i) => {
      // Future positions get exactly zero weight.
      for (let j = i + 1; j < row.length; j++) expect(row[j]).toBe(0);
      // Valid positions sum to 1.
      const sum = row.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1, 6);
    });
  });

  it('is deterministic for the same inputs', () => {
    const a = computeAttentionMatrix(8, 2, 3, 8);
    const b = computeAttentionMatrix(8, 2, 3, 8);
    expect(a.matrix).toEqual(b.matrix);
    expect(a.archetype.id).toBe(b.archetype.id);
  });

  it('cycles through every archetype across layers/heads', () => {
    const seen = new Set<string>();
    for (let layer = 0; layer < ATTENTION_ARCHETYPES.length; layer++) {
      seen.add(computeAttentionMatrix(5, layer, 0, 1).archetype.id);
    }
    expect(seen.size).toBe(ATTENTION_ARCHETYPES.length);
  });

  it('the "previous" archetype puts most weight one step back', () => {
    // archetypeIndex = (layer * numHeads + head) % archetypes.length = (0*6 + 1) % 6 = 1 -> 'previous'.
    const { matrix, archetype } = computeAttentionMatrix(10, 0, 1, ATTENTION_ARCHETYPES.length);
    expect(archetype.id).toBe('previous');
    const row = matrix[7];
    const maxIdx = row.indexOf(Math.max(...row));
    expect(maxIdx).toBe(6);
  });
});

describe('simpleTokenize', () => {
  it('splits words and punctuation', () => {
    expect(simpleTokenize('The cat sat.')).toEqual(['The', 'cat', 'sat', '.']);
  });

  it('handles contractions as single tokens', () => {
    expect(simpleTokenize("it's tired")).toEqual(["it's", 'tired']);
  });
});
