import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown, { type Components } from "react-markdown";
import { describe, expect, it } from "vitest";
import { rehypeCitationMarkers, splitCitationMarkers } from "../lib/citations";

const citationTestComponents: Components = {
  span: ({ node, children, ...props }) => {
    const marker = node?.data as { citationNumber?: unknown } | undefined;
    if (typeof marker?.citationNumber === "number") {
      return createElement(
        "button",
        { "data-citation-number": marker.citationNumber },
        `[${marker.citationNumber}]`,
      );
    }
    return createElement("span", props, children);
  },
};

describe("splitCitationMarkers", () => {
  it("keeps sentence punctuation outside a citation token", () => {
    expect(splitCitationMarkers("Yes [1].")).toEqual([
      { kind: "text", value: "Yes " },
      { kind: "citation", number: 1 },
      { kind: "text", value: "." },
    ]);
  });

  it("supports adjacent citations and keeps their order", () => {
    expect(splitCitationMarkers("The rule applies [2][1].")).toEqual([
      { kind: "text", value: "The rule applies " },
      { kind: "citation", number: 2 },
      { kind: "citation", number: 1 },
      { kind: "text", value: "." },
    ]);
  });

  it("leaves unmarked answers as plain text", () => {
    expect(splitCitationMarkers("Not enough evidence.")).toEqual([
      { kind: "text", value: "Not enough evidence." },
    ]);
  });
});

describe("rehypeCitationMarkers", () => {
  it("renders Markdown structure and leaves citation markers clickable", () => {
    const answer =
      "**Direct answer** [1].\n\n- First item [1].\n- Second item `[2]` stays code.";
    const html = renderToStaticMarkup(
      createElement(
        ReactMarkdown,
        {
          components: citationTestComponents,
          rehypePlugins: [rehypeCitationMarkers],
        },
        answer,
      ),
    );

    expect(html).toContain("<strong>Direct answer</strong>");
    expect(html).toContain("<ul>");
    expect(html).toContain('<button data-citation-number="1">[1]</button>');
    expect(html).toContain("<code>[2]</code>");
    expect(html.match(/data-citation-number/g)).toHaveLength(2);
  });
});
