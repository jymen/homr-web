/** save_staff_positions against the bytes homr wrote, from Python's multi staffs. */

import { describe, expect, it } from "vitest";
import { createMask } from "../src/image/plane.js";
import { createStaff, createStaffPoint } from "../src/model/staff.js";
import {
  formatStaffPositions,
  staffBoxes,
  staffPositions,
} from "../src/pipeline/staff-positions.js";
import {
  goldenPageOf,
  listGoldenFixtures,
  readerFor,
} from "./support/golden.js";

for (const fixture of listGoldenFixtures()) {
  const page = goldenPageOf(fixture);

  describe(`save_staff_positions ${fixture.name}`, () => {
    it("writes staff-positions.txt byte for byte", () => {
      const want = page.staffPositionsText();
      expect(want.endsWith("\n")).toBe(true);
      expect(
        formatStaffPositions(page.multiStaffs(), page.preprocessed())
      ).toBe(want);
    });

    it("gives the app server's staves.json, parsed by its own Go code", () => {
      const want: unknown = JSON.parse(readerFor(fixture).text("staves.json"));
      expect(
        staffBoxes(staffPositions(page.multiStaffs(), page.preprocessed()))
      ).toEqual(want);
    });
  });
}

describe("staffBoxes", () => {
  it("sorts by cy stably and numbers after the sort", () => {
    const at = (cy: number, cx: number) => ({
      cx,
      cy,
      h: 0.1,
      isGrandstaff: false,
      w: 0.5,
    });
    expect(
      staffBoxes([at(0.5, 1), at(0.2, 2), at(0.5, 3)]).map((b) => [
        b.index,
        b.cx,
      ])
    ).toEqual([
      [0, 2],
      [1, 1],
      [2, 3],
    ]);
  });
});

describe("printedClef", () => {
  /** Two straight staves 17 px apart from x 150, tops at y 200 and 400. */
  const staffAt = (top: number) =>
    createStaff(
      [150, 600, 1100, 1700].map((x) =>
        createStaffPoint(
          x,
          [0, 17, 34, 51, 68].map((dy) => top + dy),
          0
        )
      )
    );
  const page = { height: 600, width: 1920 };
  /** A clef-sized blob at the start of the staff whose top line is at `top`. */
  const maskWithClefAt = (top: number) => {
    const mask = createMask(page.width, page.height);
    for (let y = top - 25; y < top + 65; y += 1) {
      mask.data.fill(1, y * mask.width + 166, y * mask.width + 208);
    }
    return mask;
  };
  const multi = (
    ...staffs: [ReturnType<typeof staffAt>, ...ReturnType<typeof staffAt>[]]
  ) => [{ connections: [], staffs }];

  it("says which staff prints a clef at its start, and keeps it through the sort", () => {
    const boxes = staffBoxes(
      staffPositions(
        multi(staffAt(400), staffAt(200)),
        page,
        maskWithClefAt(200)
      )
    );
    expect(boxes.map((b) => [b.index, b.printedClef])).toEqual([
      [0, true],
      [1, false],
    ]);
  });

  it("is absent without the mask, so the server's staves stay as they were", () => {
    const [box] = staffBoxes(staffPositions(multi(staffAt(200)), page));
    expect(box).toBeDefined();
    expect(box && "printedClef" in box).toBe(false);
  });

  it("is absent on a grand staff, which is never checked", () => {
    const grand = { ...staffAt(200), isGrandstaff: true };
    const [box] = staffBoxes(
      staffPositions(multi(grand), page, maskWithClefAt(200))
    );
    expect(box && "printedClef" in box).toBe(false);
  });
});

describe("formatStaffPositions", () => {
  it("writes nothing for no staff", () => {
    expect(formatStaffPositions([], { height: 10, width: 10 })).toBe("");
  });

  it("writes Python's str(float): a whole number keeps its .0 and a small one its two-digit exponent", () => {
    const staff = createStaff(
      [0, 10].map((x) => createStaffPoint(x, [0, 0.01, 0.02, 0.03, 0.04], 0))
    );
    expect(
      formatStaffPositions([{ connections: [], staffs: [staff] }], {
        height: 1000,
        width: 10,
      })
    ).toBe("0 0.5 2e-05 1.0 4e-05\n");
  });

  it("takes the centre as `y1 + height / 2`, where `(y1 + y2) / 2` prints another number", () => {
    const staff = createStaff(
      [0, 10].map((x) => createStaffPoint(x, [0.1, 0.25, 0.4, 0.55, 0.7], 0))
    );
    expect((0.1 + 0.7) / 2 / 1000).not.toBe((0.1 + (0.7 - 0.1) / 2) / 1000);
    expect(
      formatStaffPositions([{ connections: [], staffs: [staff] }], {
        height: 1000,
        width: 10,
      })
    ).toBe("0 0.5 0.0004 1.0 0.0006\n");
  });
});
