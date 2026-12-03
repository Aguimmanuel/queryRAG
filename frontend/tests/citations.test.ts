import { describe, expect, it } from "vitest";
import { splitCitationMarkers } from "../lib/citations";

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
