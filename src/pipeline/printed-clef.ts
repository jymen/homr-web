/**
 * A staff line printed with no clef, as tune books print every line of a
 * tune after its first: the transformer was trained on staves that all
 * start with a clef, and on one that does not it reads a clef anyway,
 * clef_C3 with no key, and names every note as on an alto staff. homr has
 * no answer to it; this is the port's own.
 *
 * Segnet does see that the clef is missing: its clefs_keys mask is empty at
 * the start of such a staff. Given that, the staff carries the clef and key
 * in force from the staff before it in the same voice, and its notes are
 * named again under them. Each note keeps its staff position, so a note the
 * model put on the top space stays on the top space; only its name changes.
 */

import type { Mask } from "../image/plane.js";
import type { Staff } from "../model/staff.js";
import type { DecodedSymbol } from "../transformer/symbol.js";
import {
  EMPTY,
  isToken,
  type LiftToken,
  type RhythmToken,
} from "../transformer/vocabulary.js";
import { clefOffset, diatonicStep } from "./note-columns.js";

/** The window searched for the clef, in unit sizes from the staff's first grid point: before it, and after it. */
const CLEF_WINDOW_BEFORE = 1;
const CLEF_WINDOW_AFTER = 8;
/** And above and below the outer lines, in unit sizes. */
const CLEF_WINDOW_MARGIN = 1;
/**
 * The clefs_keys pixels that make a printed clef, in square unit sizes. A
 * treble clef is about 2.5 by 5 units and fills roughly a third of that, 4
 * or more; a staff printed with none has none, or a speck from a repeat's
 * dots.
 */
const CLEF_MIN_AREA = 1.5;

/**
 * Whether segnet saw a clef at the start of this staff. `clefsKeys` is the
 * filtered clefs_keys mask, in the space of the page `staff` was found on.
 */
export function hasPrintedClef(clefsKeys: Mask, staff: Staff): boolean {
  return clefInkAtStart(clefsKeys, staff) >= CLEF_MIN_AREA;
}

/** The clefs_keys pixels at the start of the staff, in square unit sizes. */
export function clefInkAtStart(clefsKeys: Mask, staff: Staff): number {
  const unit = staff.averageUnitSize;
  const x0 = Math.max(0, Math.floor(staff.minX - CLEF_WINDOW_BEFORE * unit));
  const x1 = Math.min(
    clefsKeys.width,
    Math.ceil(staff.minX + CLEF_WINDOW_AFTER * unit)
  );
  const y0 = Math.max(0, Math.floor(staff.minY - CLEF_WINDOW_MARGIN * unit));
  const y1 = Math.min(
    clefsKeys.height,
    Math.ceil(staff.maxY + CLEF_WINDOW_MARGIN * unit)
  );
  let ink = 0;
  for (let y = y0; y < y1; y += 1) {
    const row = y * clefsKeys.width;
    for (let x = x0; x < x1; x += 1) {
      if ((clefsKeys.data[row + x] ?? 0) > 0) {
        ink += 1;
      }
    }
  }
  return ink / (unit * unit);
}

/** The clef and key in force at the end of a staff, as rhythm tokens. */
export interface ClefInForce {
  readonly clef?: RhythmToken;
  readonly key?: RhythmToken;
}

const KEY_PREFIX = "keySignature_";
const isClef = (rhythm: string) => rhythm.startsWith("clef");
const isKey = (rhythm: string) => rhythm.startsWith(KEY_PREFIX);
/** Where a staff's head (its clef, key and time) ends. */
const endsHead = (rhythm: string) =>
  rhythm.startsWith("note") ||
  rhythm.startsWith("rest") ||
  rhythm.includes("barline") ||
  rhythm.startsWith("repeat") ||
  rhythm.startsWith("volta");

/** The upper clef and the key in force after `symbols`, starting from `before`. */
export function clefInForceAfter(
  symbols: readonly DecodedSymbol[],
  before: ClefInForce
): ClefInForce {
  let { clef, key } = before;
  for (const { position, rhythm } of symbols) {
    if (isClef(rhythm) && position !== "lower") {
      clef = rhythm;
    } else if (isKey(rhythm)) {
      key = rhythm;
    }
  }
  return {
    ...(clef === undefined ? {} : { clef }),
    ...(key === undefined ? {} : { key }),
  };
}

const SHARP_ORDER = "FCGDAEB";
const FLAT_ORDER = "BEADGCF";
const LETTERS = "CDEFGAB";
const PITCH_LETTER = /^([A-G])\d$/;

const fifthsOf = (key: string | undefined): number =>
  key === undefined ? 0 : Number.parseInt(key.slice(KEY_PREFIX.length), 10);

/** The lift the key gives this pitch's letter: "#", "b", or EMPTY for none. */
export function keyLift(fifths: number, pitch: string): LiftToken {
  const letter = pitch.match(PITCH_LETTER)?.[1];
  if (letter === undefined) {
    return EMPTY;
  }
  if (fifths > 0 && SHARP_ORDER.indexOf(letter) < fifths) {
    return "#";
  }
  if (fifths < 0 && FLAT_ORDER.indexOf(letter) < -fifths) {
    return "b";
  }
  return EMPTY;
}

const pitchOfStep = (step: number): string =>
  `${LETTERS[((step % 7) + 7) % 7]}${Math.floor(step / 7)}`;

/**
 * A staff with no printed clef, decoded: the clef and key at its head become
 * the ones in force, and each note before any clef change is named again on
 * the same staff position. A note whose lift is the model's key's for its
 * letter takes the carried key's for its new letter; any other lift is a
 * printed accidental, or one the bar carries, and stays.
 *
 * A note the shift would name off the pitch vocabulary (above B9 or below
 * C0, which no real staff reaches) keeps its name.
 *
 * Unchanged when nothing is in force (the first staff of a voice) or the
 * model read no clef at the head.
 */
export function carryClefInForce(
  symbols: readonly DecodedSymbol[],
  inForce: ClefInForce
): DecodedSymbol[] {
  const headEnd = symbols.findIndex(({ rhythm }) => endsHead(rhythm));
  const head = headEnd < 0 ? symbols : symbols.slice(0, headEnd);
  const read = head.find(
    ({ position, rhythm }) => isClef(rhythm) && position !== "lower"
  );
  const carriedClef = inForce.clef;
  if (carriedClef === undefined || read === undefined) {
    return [...symbols];
  }
  const readOffset = clefOffset(read.rhythm);
  const carriedOffset = clefOffset(carriedClef);
  if (readOffset === undefined || carriedOffset === undefined) {
    return [...symbols];
  }
  const shift = carriedOffset - readOffset;
  const readFifths = fifthsOf(head.find(({ rhythm }) => isKey(rhythm))?.rhythm);
  const carriedFifths = fifthsOf(inForce.key);
  const carriedKey = inForce.key;
  let renaming = true;
  return symbols.map((symbol, index) => {
    const inHead = headEnd < 0 || index < headEnd;
    if (inHead && symbol === read) {
      return { ...symbol, rhythm: carriedClef };
    }
    if (inHead && isKey(symbol.rhythm) && carriedKey !== undefined) {
      return { ...symbol, rhythm: carriedKey };
    }
    if (!inHead && isClef(symbol.rhythm) && symbol.position !== "lower") {
      renaming = false;
    }
    if (!(renaming && symbol.rhythm.startsWith("note"))) {
      return symbol;
    }
    const step = diatonicStep(symbol.pitch);
    if (step === null) {
      return symbol;
    }
    const pitch = pitchOfStep(step + shift);
    if (!isToken("pitch", pitch)) {
      return symbol;
    }
    const lift =
      symbol.lift === keyLift(readFifths, symbol.pitch)
        ? keyLift(carriedFifths, pitch)
        : symbol.lift;
    return { ...symbol, lift, pitch };
  });
}
