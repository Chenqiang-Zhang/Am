// The context-reading screen (FINAL_DESIGN 7): what app/web/src/components/LiveDialogue.tsx's onSubmit sends for a
// typed message while the system's yes/no question is on screen. This screen reads no typed reply itself: a message
// that is exactly one answer word ("はい", "どっちでも", "no thanks") goes as the question's button answer, anything
// else goes whole as text, for the server to read in context. It imports bareAnswer from the version's repo folder
// (--repo; Node 22.18 or later strips the TypeScript types), so it follows that repo's freeAnswer.ts.
//
// Input, as one JSON object on stdin with --stdin:  {"message": "...", "key": "price:10", "label": "$10", "kind": "price"}
// or as flags:  --message TEXT --key price:10 --label '$10' --kind price
// "key" null or left out: no question on screen. "label" and "kind" are accepted and not used (onSubmit sends the
// key only). --repo REPO is required.
//
// Output, one JSON object on stdout: the fields onSubmit sends besides state, dialogue_id and lang:
// {"text": ...} or {"answer": {"key", "answer"}}, never both; {} if it sends nothing (blank input).
// A warning goes to stderr when the repo's onSubmit is not the one replicated here (ON_SUBMIT, compared with
// whitespace collapsed); the emulator fails when the repo's freeAnswer.ts has no bareAnswer.
//
// onSubmit of this screen (LiveDialogue.tsx), replicated in onSubmit() below:
//   const text = input.trim();
//   if (!text) return;
//   const answer = question ? bareAnswer(text) : null;
//   if (question && answer) send({ answer: { key: question.key, answer } }, text, true);
//   else send({ text }, text, true);

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const COMPONENTS = "app/web/src/components";
// LiveDialogue.tsx's onSubmit as this emulator replicates it
const ON_SUBMIT = `
  function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const text = input.trim();
    if (!text) return;
    const answer = question ? bareAnswer(text) : null;
    if (question && answer) send({ answer: { key: question.key, answer } }, text, true);
    else send({ text }, text, true);
  }`;

function options(argv) {
  const opts = {};
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === "--stdin") opts.stdin = true;
    else if (flag.startsWith("--")) opts[flag.slice(2)] = argv[++i]; // the value verbatim, even if it starts with "-"
    else throw new Error(`unexpected argument: ${flag}`);
  }
  return opts;
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

const squeeze = (source) => source.replace(/\s+/g, " ").trim();

// `function onSubmit(...) { ... }` in the source, its braces counted; null when there is none
function functionSource(source, name) {
  const start = source.indexOf(`function ${name}(`);
  if (start < 0) return null;
  const open = source.indexOf("{", source.indexOf(")", start));
  let depth = 0;
  for (let i = open; open >= 0 && i < source.length; i++) {
    if (source[i] === "{") depth += 1;
    else if (source[i] === "}" && --depth === 0) return source.slice(start, i + 1);
  }
  return null;
}

function warnIfChanged(path) {
  try {
    const found = functionSource(readFileSync(path, "utf8"), "onSubmit");
    if (found === null || squeeze(found) !== squeeze(ON_SUBMIT)) {
      process.stderr.write(`warning: the onSubmit in ${path} is not the one context_v1.mjs replicates\n`);
    }
  } catch {
    process.stderr.write(`warning: cannot read ${path}\n`);
  }
}

// LiveDialogue.tsx's onSubmit, with send() returning its body
function onSubmit(input, question, { bareAnswer }) {
  const text = input.trim();
  if (!text) return {};
  const answer = question ? bareAnswer(text) : null;
  if (question && answer) return { answer: { key: question.key, answer } };
  else return { text };
}

const opts = options(process.argv.slice(2));
if (!opts.repo) throw new Error("--repo is required: the version's repo folder");
const input = opts.stdin ? JSON.parse(await readStdin()) : opts;
const freeAnswer = join(opts.repo, COMPONENTS, "freeAnswer.ts");
warnIfChanged(join(opts.repo, COMPONENTS, "LiveDialogue.tsx"));
const module = await import(pathToFileURL(freeAnswer).href);
if (typeof module.bareAnswer !== "function") {
  throw new Error(`${freeAnswer} has no bareAnswer: the repo's screen is not the context-reading one`);
}
const question = input.key ? { key: input.key, label: input.label ?? "", kind: input.kind } : null;
process.stdout.write(JSON.stringify(onSubmit(input.message ?? "", question, module)) + "\n");
