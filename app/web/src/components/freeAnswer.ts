import type { Answer } from "../types/dialogue";

// The screen's one shortcut for a typed message while the system's yes/no question is on screen: a message that is
// exactly one answer word ("はい", "どっちでも", "no thanks") is sent as that question's button answer. Everything
// else goes to the server whole, as text, even when it starts with an answer word ("いいえ、2000円以下で") or reads
// like one ("いらないかな"): the server knows the question on screen and the last turns, so it can tell an answer from
// a pushback ("？苦手ですよ") or a new condition. The same goes for words that may agree with or object to what the
// system read rather than answer its question: "いや", "いえ", "だめ", "そう", "そうそう" are no answer words.

const WORDS: Record<Answer, string[]> = {
  yes: ["はい", "うん", "ええ", "お願い", "お願いします", "おねがい", "ぜひ", "もちろん", "いいね", "いいよ", "オッケー",
        "yes", "yeah", "yep", "sure", "ok", "okay", "yes please", "of course"],
  no: ["いいえ", "ノー", "no", "nope", "no thanks"],
  no_preference: ["どちらでも", "どちらでもいい", "どっちでも", "どっちでもいい", "なんでも", "なんでもいい", "こだわらない",
                  "気にしない", "おまかせ", "either", "whatever", "no preference", "doesn't matter", "i don't care"],
};

const ANSWER_OF = new Map<string, Answer>(
  (Object.entries(WORDS) as [Answer, string[]][])
    .flatMap(([answer, words]) => words.map((word): [string, Answer] => [word, answer])),
);

// What may follow the word: a mark, a long vowel ("いいよー") or a laugh ("笑").
const MARK = /[!！。.、,~〜ー笑]$/u;
// A laugh written "w" ("いいねw"), after anything but a letter: the w of "now" is part of the word.
const LAUGH = /(?:^|[^a-z])(w+)$/;
// A long "ええー" sounds surprised ("what?"), not like the "ええ" of "yes".
const SURPRISED = /^ええ[~〜ー]/u;

// NFKC (full-width letters and marks to half-width, "ｵｯｹｰ" to "オッケー"), lower case, the apostrophe of "don’t" as
// "'", and one space between words
function normalize(text: string): string {
  return text.normalize("NFKC").toLowerCase().replace(/[‘’]/g, "'").replace(/\s+/g, " ").trim();
}

/**
 * The answer when the whole of `text` is one answer word, followed by nothing but marks, long vowels and laughs
 * ("はい！", "いいよー", "いいね笑", "Sure."); null for anything else, which goes to the server as text.
 */
export function bareAnswer(text: string): Answer | null {
  let rest = normalize(text);
  if (SURPRISED.test(rest)) return null;
  for (;;) {
    // looked up before each cut, so that a word's own long vowel ("オッケー", "ノー") stays
    const answer = ANSWER_OF.get(rest);
    if (answer) return answer;
    const cut = MARK.test(rest) ? 1 : (LAUGH.exec(rest)?.[1].length ?? 0);
    if (cut === 0) return null;
    rest = rest.slice(0, -cut).trimEnd();
  }
}
