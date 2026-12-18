import type { Answer } from "../types/dialogue";

// A typed reply to the system's yes/no question ("いらないかな", "どっちでもいい", "yes, and under $10").
// The parser reads graph words only, so on its own it drops such replies. The screen turns them into the same
// answer the buttons send, and passes on what follows a leading reply ("いいえ、2000円以下で") as free text.
// A rule of the screen, not of the parser: the evaluations (E2, B layer) never go through it.

// a price in the words after a reply: "いいえ、20ドル以下で" names the budget itself
const PRICE = /[0-9０-９]|円|ドル|\$|¥|￥|dollar|yen/i;

export interface ReadAnswer {
  answer: Answer;
  rest: string | null; // the text after the reply, for the parser; null when the whole message was the reply
}

const ANY = [
  /^(どちらでも|どっちでも|どうでも|なんでも|何でも)(いい|良い|よい|大丈夫|オッケー|ok)?$/,
  /^(特に)?(こだわらない|こだわりはない|こだわりない|気にしない|気にならない)$/,
  /^(特にない|とくにない|特になし|わからない|分からない|わかんない|おまかせ|お任せ|任せる|まかせる)$/,
  /^(either|whatever|any|anything|i don'?t care|don'?t care|doesn'?t matter|no preference|not sure|either is fine|either way)$/,
];

const NO = [
  /^(いいえ|いえ|いや|いやだ|やだ|嫌|ノー|だめ|ダメ|違う|ちがう|パス|苦手|遠慮します|結構です)$/,
  /^(いらない|要らない|いりません|要りません|不要|なし|無し|なしで|ない|ないほうがいい|ない方がいい)$/,
  /^(なくていい|なくてもいい|無くていい|無くてもいい|欲しくない|ほしくない|必要ない|必要なし|いらん|要らん)$/,
  /^(no|nope|nah|no thanks|not really|no way|skip)$/,
];

const YES = [
  /^(はい|うん|ええ|そう|そうそう|お願い|お願いします|おねがい|ぜひ|是非|もちろん)$/,
  /^(欲しい|ほしい|いる|要る|必要|あり|ありで|ある方がいい|あるほうがいい|好き|いいね|いいよ|いいですね|オッケー|おk)$/,
  /^(yes|yeah|yep|yup|sure|ok|okay|yes please|of course|definitely)$/,
];

const PARTICLES = /^(は|が|も|って|とか|なら|の方は|のほうは|は特に|要素は|要素も|は別に)+/;
// polite and casual endings that do not change the reply ("いらないかなあ" is "いらない")
const ENDINGS = /(です|でした|ですね|ですよ|ますね|だね|だよ|だな|かな|かなあ|かなぁ|かも|かもしれない|かも|ね|よ|な|わ|さ|っす|ー|〜|~|w+|笑)+$/;
// "特にいらない", "別にどっちでも": the adverb does not change the reply
const ADVERBS = /^(特に|とくに|別に|べつに|あまり|あんまり|そんなに|全然|ぜんぜん|まあ|まぁ)/;
const PUNCTUATION = /[\s。、．，,.!！?？…・「」『』"()（）]+/g; // not the apostrophe of "don't"

function normalize(text: string): string {
  return text
    .normalize("NFKC") // full-width letters and digits to half-width
    .toLowerCase()
    .replace(/[‘’]/g, "'")
    .replace(PUNCTUATION, " ")
    .trim();
}

function classify(phrase: string): Answer | null {
  const words = phrase.replace(/\s+/g, " ").trim();
  if (!words) return null;
  // English keeps its spaces; Japanese drops them, then its endings
  const japanese = words.replace(/ /g, "").replace(ENDINGS, "");
  for (const candidate of [words, japanese, japanese.replace(ADVERBS, "")]) {
    if (ANY.some((pattern) => pattern.test(candidate))) return "no_preference";
    if (NO.some((pattern) => pattern.test(candidate))) return "no";
    if (YES.some((pattern) => pattern.test(candidate))) return "yes";
  }
  return null;
}

/**
 * What to send for a typed reply to a price question: the answer, unless the words after it name a price of their
 * own. "いいえ、20ドル以下で" sets the budget to $20; with the "no" as well it would also mean "more than $10".
 */
export function priceOverrides(read: ReadAnswer): boolean {
  return read.rest !== null && PRICE.test(read.rest);
}

/**
 * The answer to the question named `label` in `text`, or null when the text is not a short reply.
 * - The whole text is a reply: "いらないかな", "どっちでもいい", "yes".
 * - The text names the question first: "ゾンビはいらない", "ゾンビはどっちでもいい".
 * - A reply, then more: "いいえ、2000円以下で" (the rest goes to the parser).
 */
export function readAnswer(text: string, label: string): ReadAnswer | null {
  const plain = normalize(text);
  if (!plain) return null;

  const whole = classify(plain);
  if (whole) return { answer: whole, rest: null };

  const name = normalize(label);
  if (name && plain.startsWith(name)) {
    const tail = plain.slice(name.length).replace(/ /g, "").replace(PARTICLES, "");
    const named = classify(tail);
    if (named) return { answer: named, rest: null };
  }

  // a reply, a punctuation mark, and more ("いいえ、2000円以下で"). Not a space: "no zombies" is not a reply.
  // The original text is split, so the rest keeps its own words.
  const split = text.trim().match(/^(.{1,16}?)[。、．，,.!！?？]+\s*(.+)$/s);
  if (split) {
    const head = classify(normalize(split[1]));
    const rest = split[2].trim();
    if (head) return { answer: head, rest: classify(normalize(rest)) ? null : rest }; // "いや、いらない"
  }
  return null;
}
