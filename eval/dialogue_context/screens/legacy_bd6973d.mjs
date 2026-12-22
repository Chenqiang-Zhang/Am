// The keyword attempt's screen (commit bd6973d): what app/web/src/components/LiveDialogue.tsx's onSubmit sends for a
// typed message while the system's yes/no question is on screen. It imports freeAnswer.ts from the version's repo
// folder (--repo; Node 22.18 or later strips the TypeScript types). The only change from 1fdd953 is that readAnswer
// also takes the question's kind, and returns null for a pushback or a word of taste after a price question.
//
// Input, as one JSON object on stdin with --stdin:  {"message": "...", "key": "price:10", "label": "$10", "kind": "price"}
// or as flags:  --message TEXT --key price:10 --label '$10' --kind price
// "key" null or left out: no question on screen. --repo REPO is required.
//
// Output, one JSON object on stdout: the fields onSubmit sends besides state, dialogue_id and lang:
// {"text": ...}, or {"answer": {"key", "answer"}} with or without "text"; {} if it sends nothing (blank input).
// A warning goes to stderr when the repo's freeAnswer.ts or LiveDialogue.tsx is not the bd6973d one.
//
// onSubmit at bd6973d (LiveDialogue.tsx lines 117-131), replicated in onSubmit() below:
//   const text = input.trim();
//   if (!text) return;
//   const read = question ? readAnswer(text, question.label, question.kind) : null;
//   if (question && read && question.kind === "price" && priceOverrides(read)) {
//     send({ text: read.rest! }, text, true);
//   } else if (question && read) {
//     send({ answer: { key: question.key, answer: read.answer }, ...(read.rest ? { text: read.rest } : {}) }, text, true);
//   } else {
//     send({ text }, text, true);
//   }

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const COMPONENTS = "app/web/src/components";
// git blob ids at bd6973d (git rev-parse bd6973d:<path>)
const BLOBS = {
  "freeAnswer.ts": "b88e6b2519e86e578e18531311745cb5d5c6339d",
  "LiveDialogue.tsx": "3051cfcbe7ebeb1771113e1dfee940218a81175e",
};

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

function blob(path) {
  const bytes = readFileSync(path);
  return createHash("sha1").update(`blob ${bytes.length}\0`).update(bytes).digest("hex");
}

function warnIfChanged(path, name) {
  try {
    if (blob(path) !== BLOBS[name]) process.stderr.write(`warning: ${path} is not the bd6973d ${name}\n`);
  } catch {
    process.stderr.write(`warning: cannot read ${path}\n`);
  }
}

// LiveDialogue.tsx's onSubmit, with send() returning its body
function onSubmit(input, question, { readAnswer, priceOverrides }) {
  const text = input.trim();
  if (!text) return {};
  const read = question ? readAnswer(text, question.label, question.kind) : null;
  if (question && read && question.kind === "price" && priceOverrides(read)) {
    return { text: read.rest };
  } else if (question && read) {
    return { answer: { key: question.key, answer: read.answer }, ...(read.rest ? { text: read.rest } : {}) };
  } else {
    return { text };
  }
}

const opts = options(process.argv.slice(2));
if (!opts.repo) throw new Error("--repo is required: the version's repo folder");
const input = opts.stdin ? JSON.parse(await readStdin()) : opts;
const freeAnswer = join(opts.repo, COMPONENTS, "freeAnswer.ts");
warnIfChanged(freeAnswer, "freeAnswer.ts");
warnIfChanged(join(opts.repo, COMPONENTS, "LiveDialogue.tsx"), "LiveDialogue.tsx");
const module = await import(pathToFileURL(freeAnswer).href);
const question = input.key ? { key: input.key, label: input.label ?? "", kind: input.kind } : null;
process.stdout.write(JSON.stringify(onSubmit(input.message ?? "", question, module)) + "\n");
