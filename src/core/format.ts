/**
 * Human-readable formatting helpers shared across the app.
 */

/** Format a raw parameter count: 6_738_000_000 -> "6.74B". */
export function formatCount(n: number): string {
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return `${Math.round(n)}`;
}

/** Format a byte count into GB/MB with sensible precision. */
export function formatBytes(bytes: number): string {
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / 1024 ** 2;
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  const kb = bytes / 1024;
  return `${kb.toFixed(0)} KB`;
}

export function bytesToGB(bytes: number): number {
  return bytes / 1024 ** 3;
}

/** Format large FLOP counts: 1.2e15 -> "1.20 PFLOP". */
export function formatFlops(flops: number): string {
  const units: Array<[number, string]> = [
    [1e18, 'EFLOP'],
    [1e15, 'PFLOP'],
    [1e12, 'TFLOP'],
    [1e9, 'GFLOP'],
    [1e6, 'MFLOP'],
  ];
  for (const [scale, label] of units) {
    if (flops >= scale) return `${(flops / scale).toFixed(2)} ${label}`;
  }
  return `${Math.round(flops)} FLOP`;
}

/** Compact percentage with adaptive precision for tiny values. */
export function formatPercent(p: number): string {
  if (p === 0) return '0%';
  if (p < 0.01) return `${p.toExponential(1)}%`;
  if (p < 1) return `${p.toFixed(2)}%`;
  return `${p.toFixed(1)}%`;
}

export function formatHours(hours: number): string {
  if (hours < 1 / 60) return `${(hours * 3600).toFixed(0)} s`;
  if (hours < 1) return `${(hours * 60).toFixed(1)} min`;
  if (hours < 48) return `${hours.toFixed(1)} h`;
  return `${(hours / 24).toFixed(1)} days`;
}

export function formatUSD(usd: number): string {
  if (usd < 0.01) return '<$0.01';
  if (usd < 100) return `$${usd.toFixed(2)}`;
  return `$${usd.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
}
