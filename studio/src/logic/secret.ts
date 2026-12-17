// Link codes work like passwords: shown masked, revealed only on request and for a short time.

export const REVEAL_MS = 20_000;

export function maskCode(code: string | null | undefined): string {
  if (!code) return "";
  return "•".repeat(Math.min(code.length, 24));
}

/** The cell text as it may be shown on screen: the code inside it is masked. */
export function maskedCell(cell: string, code: string | null | undefined): string {
  return code ? cell.split(code).join(maskCode(code)) : cell;
}
