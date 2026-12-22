// Checks bareAnswer in src/components/freeAnswer.ts, the screen's one shortcut for a typed message while the
// dialogue's question is on screen: a message that is exactly one answer word goes as the question's button answer,
// anything else goes to the server as text. A few words of each answer, written as people type them (marks, long
// vowels, laughs, full-width letters, capitals), then what must go as text: the words that may be a pushback or
// may agree with what the system read ("いや", "そう"), and sentences that hold an answer word and more.
// No test framework: Node 22.18 or later runs TypeScript itself (it strips the types). From app/web:
//
//     node scripts/freeAnswer.check.ts
//
// (or `node app/web/scripts/freeAnswer.check.ts` from the repo). Prints one line per case and fails (exit code 1)
// if any case does.

import { bareAnswer } from "../src/components/freeAnswer.ts";
import type { Answer } from "../src/types/dialogue.ts";

// null: not an answer word, the whole message goes as text
const CASES: [text: string, expected: Answer | null][] = [
  // yes
  ["はい", "yes"],
  ["はい！", "yes"],
  ["  はい  ", "yes"],
  ["うん", "yes"],
  ["ええ。", "yes"],
  ["お願いします", "yes"],
  ["おねがい", "yes"],
  ["ぜひ！", "yes"],
  ["もちろん", "yes"],
  ["いいね笑", "yes"],
  ["いいねwww", "yes"],
  ["いいよー", "yes"],
  ["オッケー", "yes"], // its own long vowel stays
  ["ｵｯｹｰ!", "yes"], // half-width kana
  ["Yes", "yes"],
  ["ｙｅｓ", "yes"], // full-width letters
  ["yeah", "yes"],
  ["Sure!", "yes"],
  ["OK", "yes"],
  ["okay.", "yes"],
  ["Yes please", "yes"],
  ["of course", "yes"],

  // no
  ["いいえ", "no"],
  ["いいえ。", "no"],
  ["ノー", "no"],
  ["ノー！", "no"],
  ["No", "no"],
  ["nope", "no"],
  ["No thanks.", "no"],

  // no preference
  ["どちらでも", "no_preference"],
  ["どちらでもいい", "no_preference"],
  ["どっちでも", "no_preference"],
  ["どっちでもいい〜", "no_preference"],
  ["なんでもいい", "no_preference"],
  ["こだわらない", "no_preference"],
  ["気にしない", "no_preference"],
  ["おまかせ", "no_preference"],
  ["either", "no_preference"],
  ["Whatever", "no_preference"],
  ["no preference", "no_preference"],
  ["Doesn't matter", "no_preference"],
  ["I don't care", "no_preference"],
  ["I don’t care", "no_preference"], // the typographic apostrophe

  // never an answer word: may object to or agree with what the system read (FINAL_DESIGN 7.1)
  ["いや", null],
  ["いや！", null],
  ["いえ", null],
  ["だめ", null],
  ["そう", null],
  ["そうそう", null],
  // ... and an answer word with other words (FINAL_DESIGN 7.1)
  ["いらないかな", null],
  ["？苦手ですよ", null],
  ["いいえ、2000円以下で", null],
  // more of each
  ["？苦手ですよ、遊ばないよ", null], // the real pushback to "$10 or less?" after "3D" was read as "2D"
  ["いや、いらない", null],
  ["はい。あと安いもの", null],
  ["yes, and under $10", null],
  ["no zombies", null],
  ["どっちでもいいです", null],
  ["苦手", null],
  ["違う", null],
  ["はい？", null], // a question mark: maybe "what?"
  ["ええー", null], // surprised, not the "ええ" of "yes"
  ["now", null], // not "no" and a laugh
  ["笑", null],
  ["", null],
];

const show = (answer: Answer | null) => answer ?? "text";

let failed = 0;
for (const [text, expected] of CASES) {
  const answer = bareAnswer(text);
  const ok = answer === expected;
  if (!ok) failed += 1;
  const got = ok ? "" : `   EXPECTED ${show(expected)}`;
  console.log(`${ok ? "ok  " : "FAIL"}  ${JSON.stringify(text)}  -> ${show(answer)}${got}`);
}
console.log(`${CASES.length - failed} of ${CASES.length} cases pass`);
if (failed > 0) throw new Error(`${failed} case(s) failed`);
