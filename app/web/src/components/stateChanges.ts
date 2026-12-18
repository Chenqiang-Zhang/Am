import type { useI18n } from "../i18n";
import type { DialogueState } from "../types/dialogue";

type DialogueDict = ReturnType<typeof useI18n>["t"]["dialogue"];

export type ChangeTone = "want" | "avoid" | "confirmed" | "removed" | "budget" | "anchor";

export interface StateChange {
  key: string; // an attribute key, "budget" or "anchor": what the conditions panel lights up
  tone: ChangeTone;
  text: string;
  tentative: string | null; // the "tentative" mark, for a condition read from free text
}

const same = (a: number | null, b: number | null) => (a ?? null) === (b ?? null);

// How the conditions moved in one turn, as the screen shows them under the user's words: what was read from
// the text, or what a button did. Compares the state the server returns for each turn; the server is not asked.
export function stateChanges(before: DialogueState, after: DialogueState, d: DialogueDict): StateChange[] {
  const changes: StateChange[] = [];
  const wasIn = new Set(before.include.map((a) => a.key));
  const wasOut = new Set(before.exclude.map((a) => a.key));
  const isIn = new Set(after.include.map((a) => a.key));
  const isOut = new Set(after.exclude.map((a) => a.key));
  const wasTentative = new Set(before.tentative ?? []);
  const isTentative = new Set(after.tentative ?? []);

  for (const a of after.include) {
    if (!wasIn.has(a.key)) {
      changes.push({ key: a.key, tone: "want", text: d.change.want(a.label),
                     tentative: isTentative.has(a.key) ? d.tentative : null });
    } else if (wasTentative.has(a.key) && !isTentative.has(a.key)) {
      changes.push({ key: a.key, tone: "confirmed", text: d.change.confirmed(a.label), tentative: null });
    }
  }
  for (const a of after.exclude) {
    if (!wasOut.has(a.key)) changes.push({ key: a.key, tone: "avoid", text: d.change.avoid(a.label), tentative: null });
  }
  for (const a of [...before.include, ...before.exclude]) {
    if (!isIn.has(a.key) && !isOut.has(a.key)) {
      changes.push({ key: a.key, tone: "removed", text: d.change.removed(a.label), tentative: null });
    }
  }
  if (!same(before.max_price, after.max_price) || !same(before.min_price, after.min_price)) {
    changes.push({ key: "budget", tone: "budget", text: d.change.budget(d.priceRange(after.min_price, after.max_price)),
                   tentative: null });
  }
  const anchorsBefore = before.anchors.map((g) => g.appid).join(",");
  const anchorsAfter = after.anchors.map((g) => g.appid).join(",");
  if (anchorsBefore !== anchorsAfter || before.relation !== after.relation) {
    changes.push(after.anchors.length === 0
      ? { key: "anchor", tone: "removed", text: d.change.anchorCleared, tentative: null }
      : { key: "anchor", tone: "anchor",
          text: d.change.anchor(after.anchors.map((g) => g.name).join(", "), d.relationName[after.relation ?? "none"]),
          tentative: after.tentative_relation ? d.tentative : null });
  } else if (before.tentative_relation && !after.tentative_relation && after.anchors.length > 0) {
    changes.push({ key: "anchor", tone: "confirmed", text: d.change.confirmed(d.relationName[after.relation ?? "none"]),
                   tentative: null });
  }
  return changes;
}
