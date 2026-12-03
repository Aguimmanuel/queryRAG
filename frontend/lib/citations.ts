export type AnswerToken =
  | { kind: "text"; value: string }
  | { kind: "citation"; number: number };

/** Split [n] markers into safe text tokens and citation links for the UI. */
export function splitCitationMarkers(answer: string): AnswerToken[] {
  const tokens: AnswerToken[] = [];
  const marker = /\[(\d+)\]/g;
  let cursor = 0;
  let match: RegExpExecArray | null;

  while ((match = marker.exec(answer)) !== null) {
    if (match.index > cursor) {
      tokens.push({ kind: "text", value: answer.slice(cursor, match.index) });
    }

    tokens.push({ kind: "citation", number: Number(match[1]) });
    cursor = marker.lastIndex;
  }

  if (cursor < answer.length) {
    tokens.push({ kind: "text", value: answer.slice(cursor) });
  }

  return tokens;
}
