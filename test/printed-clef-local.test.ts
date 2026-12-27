/**
 * GitHub issue #1 on the page it was reported from: the owner's scan of
 * "Pays Vannetais - En Dro", five two-line tunes in D and A major, treble
 * clef, 2/4, where each tune's second line prints no clef, key or time and
 * opens on `|:`. It may not be redistributed, so it is never copied here:
 * set PDF2ABC_SAMPLES to the directory holding En-dro-Pennec.pdf (the
 * AbcMusicStudio app's sample directory) and the test rasterises it at 300
 * dpi with tools/rasterise-pdf.swift into the git-ignored
 * test/fixtures/local/.pages/. Skipped wherever the file is absent.
 *
 * Before the fix every second line came out as an alto clef in C, every
 * note a seventh low (F4 where the page prints E5).
 */

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { PNG } from "pngjs";
import { describe, expect, it } from "vitest";
import { colorImageFromRgba } from "../src/image/plane.js";
import { recognizePage } from "../src/pipeline/recognize.js";
import { CPU, describeWithModels, storeOn } from "./support/models.js";
import { testOpenCv } from "./support/opencv.js";

const SAMPLES = process.env.PDF2ABC_SAMPLES ?? "";
const PDF = join(SAMPLES, "En-dro-Pennec.pdf");
const PAGES = join(import.meta.dirname, "fixtures", "local", ".pages");
const PNG_PATH = join(PAGES, "En-dro-Pennec-p1.png");
const PAGE_TIMEOUT_MS = 400_000;
const STEP = /<step>(\w)<\/step>/;
const ALTER = /<alter>(-?\d)<\/alter>/;
const OCTAVE = /<octave>(\d)<\/octave>/;

function rasterised() {
  mkdirSync(PAGES, { recursive: true });
  const tool = join(PAGES, "rasterise-pdf");
  const source = join(
    import.meta.dirname,
    "..",
    "tools",
    "rasterise-pdf.swift"
  );
  if (!existsSync(tool) || statSync(tool).mtimeMs < statSync(source).mtimeMs) {
    execFileSync("swiftc", ["-O", source, "-o", tool]);
  }
  if (!existsSync(PNG_PATH)) {
    execFileSync(tool, [PDF, PNG_PATH, "300", "1"]);
  }
  const png = PNG.sync.read(readFileSync(PNG_PATH));
  return colorImageFromRgba(png.width, png.height, png.data);
}

/** Each measure's pitches, as step, alter and octave ("F#5"), and whether it opens a system. */
function measuresOf(
  xml: string
): { readonly newSystem: boolean; readonly pitches: string[] }[] {
  return xml
    .split("<measure ")
    .slice(1)
    .map((measure) => ({
      newSystem: measure.includes('new-system="yes"'),
      pitches: [...measure.matchAll(/<pitch>([\s\S]*?)<\/pitch>/g)].map(
        ([, pitch = ""]) => {
          const step = pitch.match(STEP)?.[1] ?? "?";
          const alter = pitch.match(ALTER)?.[1];
          const octave = pitch.match(OCTAVE)?.[1] ?? "?";
          const sign = { "-1": "b", "0": "", "1": "#" }[alter ?? "0"] ?? "?";
          return `${step}${sign}${octave}`;
        }
      ),
    }));
}

const suite =
  SAMPLES !== "" && existsSync(PDF)
    ? describeWithModels
    : (title: string, body: () => void) =>
        describe.skip(
          `${title} (set PDF2ABC_SAMPLES to the directory holding En-dro-Pennec.pdf)`,
          body
        );

suite("a staff printed with no clef, on the En Dro page", () => {
  it(
    "carries each tune's treble clef and key onto its second line",
    async () => {
      const cv = await testOpenCv();
      const store = await storeOn(CPU);
      try {
        const result = await recognizePage(
          rasterised(),
          {
            backend: "wasm",
            cv,
            open: (role, batch) =>
              store.open(role, batch === undefined ? {} : { batch }),
          },
          { ocr: false }
        );
        expect(result.ok).toBe(true);
        // Each tune's first line prints its clef, its second line none:
        // what the app splits the page into tunes on.
        expect(result.staves.map((staff) => staff.printedClef)).toEqual(
          Array.from({ length: 10 }, (_, k) => k % 2 === 0)
        );
        const xml = result.musicXml;
        // One clef for the page, treble; the key changes only where a tune
        // in another key starts.
        expect(
          [...xml.matchAll(/<sign>(\w)<\/sign>\s*<line>(\d)<\/line>/g)].map(
            ([, sign, line]) => `${sign}${line}`
          )
        ).toEqual(["G2"]);
        expect(
          [...xml.matchAll(/<fifths>(-?\d+)<\/fifths>/g)].map(
            ([, fifths]) => fifths
          )
        ).toEqual(["2", "3", "2"]);
        // The first bar of every second line, as printed.
        const systems = measuresOf(xml).filter(
          (measure, k) => k === 0 || measure.newSystem
        );
        expect(systems).toHaveLength(10);
        expect(
          systems.filter((_, k) => k % 2 === 1).map((m) => m.pitches)
        ).toEqual([
          ["E5", "E5", "F#5", "G5", "G5"],
          ["E5", "F#5", "E5", "D5"],
          ["A4", "D5", "C#5", "B4", "C#5", "D5"],
          ["B4", "D5", "C#5", "B4", "D5", "C#5"],
          ["D5", "C#5", "D5", "F#5", "D5"],
        ]);
      } finally {
        await store.close();
      }
    },
    PAGE_TIMEOUT_MS
  );
});
