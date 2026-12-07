import type { Element, ElementContent, Root, RootContent, Text } from "hast";

declare module "hast" {
  interface ElementData {
    citationNumber?: number;
    citationIndex?: number;
  }
}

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

function citationNodes(value: string, nextIndex: () => number): (Text | Element)[] {
  return splitCitationMarkers(value).map((token) => {
    if (token.kind === "text") return { type: "text", value: token.value };

    return {
      type: "element",
      tagName: "span",
      properties: {},
      data: { citationNumber: token.number, citationIndex: nextIndex() },
      children: [],
    };
  });
}

function transformCitationMarkers(
  parent: Root | Element,
  nextIndex: () => number,
): void {
  const children: (RootContent | ElementContent)[] = [];

  for (const child of parent.children) {
    if (child.type === "text") {
      children.push(...citationNodes(child.value, nextIndex));
      continue;
    }

    if (
      child.type === "element" &&
      child.tagName !== "code" &&
      child.tagName !== "pre"
    ) {
      transformCitationMarkers(child, nextIndex);
    }

    children.push(child);
  }

  if (parent.type === "root") {
    parent.children = children as RootContent[];
  } else {
    parent.children = children as ElementContent[];
  }
}

/** Convert citation markers in Markdown text into elements the UI can link. */
export function rehypeCitationMarkers() {
  return (tree: Root) => {
    let index = 0;
    transformCitationMarkers(tree, () => index++);
  };
}
