import { useState, type ReactNode } from "react";
import type { Attribute, DialogueState } from "../types/dialogue";
import { useI18n } from "../i18n";
import styles from "./DialogueStatePanel.module.css";

type Kind = "want" | "avoid" | "budget" | "anchor";

const SYMBOLS: Record<Kind, string> = { want: "＋", avoid: "－", budget: "$", anchor: "★" };

interface Props {
  state: DialogueState;
  // Live dialogues only: confirm a tentative condition, or take a condition off. Without them the panel only shows.
  onConfirm?: (attribute: Attribute) => void;
  onRemove?: (attribute: Attribute) => void;
  onConfirmRelation?: () => void;
  onClear?: (what: "budget" | "anchor") => void;
  disabled?: boolean;
  changed?: Set<string>; // what the latest turn changed: attribute keys, "budget", "anchor"; they light up once
}

// The conditions the dialogue holds across turns: the part a plain chat loses when it re-reads the history.
// One line per condition, under what it does; a part without conditions is not shown.
// Conditions read from free text are tentative (dashed) until the user confirms them.
// On a phone the panel folds into one line above the conversation.
export default function DialogueStatePanel({
  state, onConfirm, onRemove, onConfirmRelation, onClear, disabled, changed,
}: Props) {
  const { t } = useI18n();
  const d = t.dialogue;
  const [open, setOpen] = useState(false);
  const anchor = state.anchors.map((game) => game.name).join(", ");
  const tentative = new Set(state.tentative ?? []);
  const tentativeRelation = anchor !== "" && (state.tentative_relation ?? false);
  const anyTentative = state.include.some((a) => tentative.has(a.key)) || tentativeRelation;
  const range = state.max_price != null || state.min_price != null
    ? d.priceRange(state.min_price, state.max_price) : null;

  const summary = [
    ...state.include.map((a) => a.label),
    ...state.exclude.map((a) => d.card.without(a.label)),
    ...(range ? [range] : []),
    ...(anchor ? [anchor] : []),
  ];

  function part(kind: Kind, title: string, rows: ReactNode) {
    return (
      <section className={styles[kind]}>
        <h3 className={styles.title}>
          <span className={styles.symbol} aria-hidden="true">{SYMBOLS[kind]}</span>
          {title}
        </h3>
        <ul className={styles.rows}>{rows}</ul>
      </section>
    );
  }

  function row(key: string, label: string, options: {
    note?: string; isTentative?: boolean; confirm?: () => void; remove?: () => void;
  }) {
    const { note, isTentative, confirm, remove } = options;
    return (
      <li key={key} className={`${isTentative ? styles.rowTentative : styles.row} ${changed?.has(key) ? styles.changed : ""}`}
          title={isTentative ? d.card.tentativeTitle : undefined}>
        <span className={styles.text}>
          <span className={styles.label}>{label}</span>
          {note && <span className={styles.note}>{note}</span>}
        </span>
        {isTentative && <span className={styles.mark}>{d.tentative}</span>}
        {isTentative && confirm && (
          <button type="button" className={styles.confirm} onClick={confirm} disabled={disabled}
                  title={d.confirm} aria-label={`${label}: ${d.confirm}`}>✓</button>
        )}
        {remove && (
          <button type="button" className={styles.remove} onClick={remove} disabled={disabled}
                  title={d.remove} aria-label={`${label}: ${d.remove}`}>✕</button>
        )}
      </li>
    );
  }

  return (
    <aside className={`${styles.panel} ${open ? styles.open : ""}`} aria-label={d.state}>
      <button type="button" className={styles.head} onClick={() => setOpen(!open)} aria-expanded={open}>
        <h2 className={styles.heading}>{d.state}</h2>
        {summary.length > 0 && <span className={styles.count}>{summary.length}</span>}
        <span className={styles.summary}>{summary.length > 0 ? summary.join(" · ") : d.stateEmpty}</span>
        <span className={styles.chevron} aria-hidden="true">▾</span>
      </button>
      <div className={styles.body}>
        {state.include.length > 0 && part("want", d.want, state.include.map((a) => row(a.key, a.label, {
          isTentative: tentative.has(a.key),
          confirm: onConfirm && (() => onConfirm(a)),
          remove: onRemove && (() => onRemove(a)),
        })))}
        {state.exclude.length > 0 && part("avoid", d.avoid, state.exclude.map((a) => row(a.key, a.label, {
          remove: onRemove && (() => onRemove(a)),
        })))}
        {range && part("budget", d.budget, row("budget", range, { remove: onClear && (() => onClear("budget")) }))}
        {anchor && part("anchor", d.anchor, row("anchor", anchor, {
          note: d.relationName[state.relation ?? "none"],
          isTentative: tentativeRelation,
          confirm: onConfirmRelation,
          remove: onClear && (() => onClear("anchor")),
        }))}
        {summary.length === 0 && <p className={styles.empty}>{onConfirm ? d.stateHelp : d.stateEmpty}</p>}
        {anyTentative && onConfirm && <p className={styles.help}>{d.tentativeHelp}</p>}
      </div>
    </aside>
  );
}
