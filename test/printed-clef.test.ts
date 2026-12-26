/**
 * A staff printed with no clef (src/pipeline/printed-clef.ts, GitHub issue
 * #1): finding it on the clefs_keys mask, and carrying the clef and key in
 * force onto what the transformer read there. The real page is in
 * test/printed-clef-local.test.ts.
 */

import { describe, expect, it } from "vitest";
import { createMask, type Mask } from "../src/image/plane.js";
import {
  createStaff,
  createStaffPoint,
  type Staff,
} from "../src/model/staff.js";
import { generateMusicXml } from "../src/musicxml/generate.js";
import { noteEventsOfStaff } from "../src/pipeline/note-columns.js";
import { joinVoice } from "../src/pipeline/parse-staffs.js";
import {
  carryClefInForce,
  clefInForceAfter,
  hasPrintedClef,
  keyLift,
} from "../src/pipeline/printed-clef.js";
import type { DecodedSymbol } from "../src/transformer/symbol.js";
import type {
  LiftToken,
  PitchToken,
  RhythmToken,
} from "../src/transformer/vocabulary.js";
import { goldenPageOf, listGoldenFixtures } from "./support/golden.js";

const IDENTITY = { offset: 0, scale: 1 };

/** A straight five-line staff 17 px apart, from x 150 to 1700, its top line at y 200. */
function straightStaff(): Staff {
  const ys = [200, 217, 234, 251, 268];
  return createStaff(
    [150, 600, 1100, 1700].map((x) => createStaffPoint(x, ys, 0))
  );
}

function maskWith(
  boxes: readonly (readonly [number, number, number, number])[]
): Mask {
  const mask = createMask(1920, 600);
  for (const [x0, y0, x1, y1] of boxes) {
    for (let y = y0; y < y1; y += 1) {
      mask.data.fill(1, y * mask.width + x0, y * mask.width + x1);
    }
  }
  return mask;
}

const symbol = (
  rhythm: RhythmToken,
  fields: Partial<Omit<DecodedSymbol, "rhythm">> = {}
): DecodedSymbol => ({
  articulation: ".",
  coordinates: null,
  lift: ".",
  pitch: ".",
  position: ".",
  rhythm,
  slur: ".",
  ...fields,
});
const note = (
  rhythm: RhythmToken,
  pitch: PitchToken,
  lift: LiftToken = "_"
): DecodedSymbol =>
  symbol(rhythm, {
    articulation: "_",
    lift,
    pitch,
    position: "upper",
    slur: "_",
  });
const clef = (rhythm: RhythmToken) =>
  symbol(rhythm, {
    articulation: "_",
    lift: "_",
    pitch: "_",
    position: "upper",
    slur: "_",
  });
const plain = (rhythm: RhythmToken) => symbol(rhythm);

const words = (symbols: readonly DecodedSymbol[]) =>
  symbols.map(({ lift, pitch, rhythm }) =>
    rhythm.startsWith("note") === false
      ? rhythm
      : `${rhythm} ${pitch}${lift === "_" ? "" : lift}`
  );

/** Tune 1's first line on the En Dro page, as the transformer reads it. */
const FIRST_LINE = [
  clef("clef_G2"),
  plain("keySignature_2"),
  plain("timeSignature/4"),
  note("note_8", "E5"),
  note("note_16", "F5", "#"),
  note("note_4", "G5"),
  plain("repeatEnd"),
];

/** Its second line, printed with no clef: read as an alto staff in C, every note a seventh low. */
const SECOND_LINE_AS_READ = [
  clef("clef_C3"),
  plain("keySignature_0"),
  note("note_8", "F4"),
  note("note_8", "G4"),
  note("note_8", "A4"),
  plain("barline"),
  note("note_8", "B4"),
  note("note_8", "E4", "#"),
  note("note_4", "G4", "N"),
  plain("repeatEnd"),
];

describe("hasPrintedClef", () => {
  it("sees a clef-sized blob at the staff's start", () => {
    expect(
      hasPrintedClef(maskWith([[166, 175, 208, 265]]), straightStaff())
    ).toBe(true);
  });

  it("sees no clef on an empty start, a repeat's dots, or a clef further along the line", () => {
    const staff = straightStaff();
    expect(hasPrintedClef(maskWith([]), staff)).toBe(false);
    expect(
      hasPrintedClef(
        maskWith([
          [165, 222, 171, 228],
          [165, 239, 171, 245],
        ]),
        staff
      )
    ).toBe(false);
    expect(hasPrintedClef(maskWith([[900, 175, 942, 265]]), staff)).toBe(false);
  });

  it("finds a clef on every single staff of the three golden pages", () => {
    for (const fixture of listGoldenFixtures()) {
      const page = goldenPageOf(fixture);
      const mask = page.mask("clefsKeys", true);
      const single = page
        .multiStaffs()
        .flatMap((ms) => ms.staffs)
        .filter((staff) => !staff.isGrandstaff);
      for (const staff of single) {
        expect(hasPrintedClef(mask, staff), fixture.name).toBe(true);
      }
    }
  });
});

describe("carryClefInForce", () => {
  const inForce = clefInForceAfter(FIRST_LINE, {});

  it("keeps the last upper clef and key", () => {
    expect(inForce).toEqual({ clef: "clef_G2", key: "keySignature_2" });
  });

  it("names the notes again under the clef and key in force", () => {
    expect(words(carryClefInForce(SECOND_LINE_AS_READ, inForce))).toEqual([
      "clef_G2",
      "keySignature_2",
      "note_8 E5",
      // G4 under no key was a natural; F under D major is a sharp.
      "note_8 F5#",
      "note_8 G5",
      "barline",
      "note_8 A5",
      // A printed sharp, and a printed natural, stay.
      "note_8 D5#",
      "note_4 F5N",
      "repeatEnd",
    ]);
  });

  it("keeps every note on its staff position", () => {
    const before = noteEventsOfStaff(SECOND_LINE_AS_READ, IDENTITY).events;
    const after = noteEventsOfStaff(
      carryClefInForce(SECOND_LINE_AS_READ, inForce),
      IDENTITY
    ).events;
    expect(after).toEqual(before);
  });

  it("changes nothing with no clef in force, or no clef read", () => {
    expect(carryClefInForce(SECOND_LINE_AS_READ, {})).toEqual(
      SECOND_LINE_AS_READ
    );
    const noClef = SECOND_LINE_AS_READ.slice(1);
    expect(carryClefInForce(noClef, inForce)).toEqual(noClef);
  });

  it("stops renaming at a clef printed inside the line", () => {
    const line = [
      ...SECOND_LINE_AS_READ.slice(0, 3),
      clef("clef_F4"),
      note("note_8", "D3"),
    ];
    expect(words(carryClefInForce(line, inForce))).toEqual([
      "clef_G2",
      "keySignature_2",
      "note_8 E5",
      "clef_F4",
      "note_8 D3",
    ]);
  });

  it("carries flats as well as sharps", () => {
    expect(keyLift(-2, "B4")).toBe("b");
    expect(keyLift(-2, "E3")).toBe("b");
    expect(keyLift(-2, "A4")).toBe("_");
    expect(keyLift(3, "G4")).toBe("#");
    expect(keyLift(3, "D4")).toBe("_");
  });

  it("writes one clef and one key for the two lines", () => {
    const voice = joinVoice([
      FIRST_LINE,
      carryClefInForce(SECOND_LINE_AS_READ, inForce),
    ]);
    const xml = generateMusicXml([voice], "");
    expect(xml.match(/<clef/g)).toHaveLength(1);
    expect(xml.match(/<fifths>/g)).toHaveLength(1);
    expect(xml).not.toContain("<line>3</line>");
  });
});
