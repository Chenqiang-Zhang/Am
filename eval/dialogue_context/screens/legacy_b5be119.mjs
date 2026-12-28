// The old screen (commit b5be119, the web app before this change): what
// app/web/src/components/LiveDialogue.tsx's onSubmit sends for a typed message while the system's yes/no question is
// on screen. It imports that freeAnswer.ts itself (Node 22.18 or later strips the TypeScript types).
//
// Input, as one JSON object on stdin with --stdin:  {"message": "...", "key": "price:10", "label": "$10", "kind": "price"}
// or as flags:  --message TEXT --key price:10 --label '$10' --kind price
// "key" null or left out: no question on screen. --repo is accepted and ignored (run_cases.py passes it to every
// screen); --free-answer PATH imports another copy of the b5be119 freeAnswer.ts.
//
// Output, one JSON object on stdout: the fields onSubmit sends besides state, dialogue_id and lang:
// {"text": ...}, or {"answer": {"key", "answer"}} with or without "text"; {} if it sends nothing (blank input).
// A warning goes to stderr when freeAnswer.ts or LiveDialogue.tsx is no longer the b5be119 one.
//
// onSubmit at b5be119 (LiveDialogue.tsx lines 117-130), replicated in onSubmit() below:
//   const text = input.trim();
//   if (!text) return;
//   const read = question ? readAnswer(text, question.label) : null;
//   if (question && read && question.kind === "price" && priceOverrides(read)) {
//     send({ text: read.rest! }, text, true);
//   } else if (question && read) {
//     send({ answer: { key: question.key, answer: read.answer }, ...(read.rest ? { text: read.rest } : {}) }, text, true);
//   } else {
//     send({ text }, text, true);
//   }

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

const COMPONENTS = "app/web/src/components";
// git blob ids at b5be119 (git rev-parse b5be119:<path>)
const BLOBS = {
  "freeAnswer.ts": "5498a781b4ebf7e5be3aa1ecc5c915dc42a022ab",
  "LiveDialogue.tsx": "b9460c2752aa9b553aa7d2b13bab2db57ce9deca",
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
    if (blob(path) !== BLOBS[name]) process.stderr.write(`warning: ${path} is not the b5be119 ${name}\n`);
  } catch {
    process.stderr.write(`warning: cannot read ${path}\n`);
  }
}

// LiveDialogue.tsx's onSubmit, with send() returning its body
function onSubmit(input, question, { readAnswer, priceOverrides }) {
  const text = input.trim();
  if (!text) return {};
  const read = question ? readAnswer(text, question.label) : null;
  if (question && read && question.kind === "price" && priceOverrides(read)) {
    return { text: read.rest };
  } else if (question && read) {
    return { answer: { key: question.key, answer: read.answer }, ...(read.rest ? { text: read.rest } : {}) };
  } else {
    return { text };
  }
}

const opts = options(process.argv.slice(2));
const input = opts.stdin ? JSON.parse(await readStdin()) : opts;
const freeAnswer = opts["free-answer"] ?? join(opts.repo ?? process.cwd(), COMPONENTS, "freeAnswer.ts");
warnIfChanged(freeAnswer, "freeAnswer.ts");
if (!opts["free-answer"]) warnIfChanged(join(dirname(freeAnswer), "LiveDialogue.tsx"), "LiveDialogue.tsx");
const module = await import(pathToFileURL(freeAnswer).href);
const question = input.key ? { key: input.key, label: input.label ?? "", kind: input.kind } : null;
process.stdout.write(JSON.stringify(onSubmit(input.message ?? "", question, module)) + "\n");
