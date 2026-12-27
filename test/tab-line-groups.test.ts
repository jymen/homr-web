/**
 * groupLines on the rows findLines reported for real pages: which runs of
 * lines make a system, and how many lines it has.
 */

import { describe, expect, it } from "vitest";
import { groupLines, type PageLine } from "../src/tab/detect.js";

const line = (
  y: number,
  x0: number,
  x1: number,
  breakLength = 0
): PageLine => ({
  breakLength,
  x0,
  x1,
  y,
  y0: Math.floor(y),
  y1: Math.ceil(y),
});

describe("groupLines", () => {
  it("keeps a staff's five lines past a beam row lying between two of them", () => {
    // "Pays Vannetais - En Dro" page 9 at 300 dpi, tune 20's second line:
    // its beams thicken the fourth line (its rows pulled up to 3130.9) and
    // leave a row of their own at 3144.5, over less than half the staff.
    // That row used to end the group at four lines, a mandolin tab by count.
    const groups = groupLines(
      {
        hidden: [],
        lines: [
          line(3068.5, 337, 2254),
          line(3090.3, 336, 2254),
          line(3113.3, 336, 2254),
          line(3130.9, 336, 2254),
          line(3144.5, 804, 1680, 143),
          line(3156.2, 336, 2237),
        ],
      },
      3508
    );
    expect(groups.map((g) => g.lines.map((l) => l.y))).toEqual([
      [3068.5, 3090.3, 3113.3, 3130.9, 3156.2],
    ]);
  });

  it("still ends a group on a full-width line at the wrong gap", () => {
    const groups = groupLines(
      {
        hidden: [],
        lines: [
          line(100, 100, 2000),
          line(122, 100, 2000),
          line(144, 100, 2000),
          line(166, 100, 2000),
          line(178, 100, 2000),
          line(188, 100, 2000),
        ],
      },
      3508
    );
    expect(groups.map((g) => g.lines.length)).toEqual([4]);
  });
});
