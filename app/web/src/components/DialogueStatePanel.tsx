import { useState } from "react";
import type { Attribute, DialogueState } from "../types/dialogue";
import { useI18n } from "../i18n";
import styles from "./DialogueStatePanel.module.css";

interface Props {
  state: DialogueState;
  // Live dialogues only: confirm a tentative condition, or take a condition off. Without them the panel only shows.
  onConfirm?: (attribute: Attribute) => void;
  onRemove?: (attribute: Attribute) => void;
  onConfirmRelation?: () => void;
  disabled?: boolean;
  changed?: Set<string>; // what the latest turn changed: attribute keys, "budget", "anchor"; they light up once
}

// The conditions the dialogue holds across turns: the part a plain chat loses when it re-reads the history.
// Conditions read from free text are tentative (dashed) until the user confirms them.
// On a phone the panel folds into one line above the conversation.
export default function DialogueStatePanel({ state, onConfirm, onRemove, onConfirmRelation, disabled, changed }: Props) {
  const { t } = useI18n();
  const d = t.dialogue;
  const [open, setOpen] = useState(false);
  const anchor = state.anchors.map((game) => game.name).join(", ");
  const tentative = new Set(state.tentative ?? []);
  const anyTentative = tentative.size > 0 || (state.tentative_relation ?? false);
  const budget = state.max_price != null || state.min_price != null;
  const lit = (key: string) => (changed?.has(key) ? styles.changed : "");

  const summary = [
    ...state.include.map((a) => a.label),
    ...state.exclude.map((a) => d.card.without(a.label)),
    ...(budget ? [d.priceRange(state.min_price, state.max_price)] : []),
    ...(anchor ? [anchor] : []),
  ];

  function pill(attribute: Attribute, kind: "want" | "avoid") {
    const isTentative = kind === "want" && tentative.has(attribute.key);
    const className = kind === "avoid" ? styles.avoid : isTentative ? styles.wantTentative : styles.want;
    return (
      <span key={attribute.key} className={`${className} ${lit(attribute.key)}`}
            title={isTentative ? d.card.tentativeTitle : undefined}>
        <span className={styles.label}>{attribute.label}</span>
        {isTentative && <span className={styles.mark}>{d.tentative}</span>}
        {isTentative && onConfirm && (
          <button type="button" className={styles.confirm} onClick={() => onConfirm(attribute)} disabled={disabled}
                  title={d.confirm} aria-label={`${attribute.label}: ${d.confirm}`}>✓</button>
        )}
        {onRemove && (
          <button type="button" className={styles.remove} onClick={() => onRemove(attribute)} disabled={disabled}
                  title={d.remove} aria-label={`${attribute.label}: ${d.remove}`}>✕</button>
        )}
      </span>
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
        <dl className={styles.rows}>
          <dt>{d.want}</dt>
          <dd>
            {state.include.length === 0 && <span className={styles.none}>{d.none}</span>}
            {state.include.map((a) => pill(a, "want"))}
          </dd>
          <dt>{d.avoid}</dt>
          <dd>
            {state.exclude.length === 0 && <span className={styles.none}>{d.none}</span>}
            {state.exclude.map((a) => pill(a, "avoid"))}
          </dd>
          <dt>{d.budget}</dt>
          <dd>
            <span className={`${budget ? styles.value : styles.none} ${lit("budget")}`}>
              {d.priceRange(state.min_price, state.max_price)}
            </span>
          </dd>
          <dt>{d.anchor}</dt>
          <dd>
            {anchor ? (
              <span className={`${styles.anchorBox} ${lit("anchor")}`}>
                <span className={styles.anchor}>{anchor}</span>
                <span className={state.tentative_relation ? styles.relationTentative : styles.relation}>
                  {d.relationName[state.relation ?? "none"]}
                  {state.tentative_relation && <span className={styles.mark}>{d.tentative}</span>}
                  {state.tentative_relation && onConfirmRelation && (
                    <button type="button" className={styles.confirm} onClick={onConfirmRelation} disabled={disabled}
                            title={d.confirm} aria-label={d.confirm}>✓</button>
                  )}
                </span>
              </span>
            ) : (
              <span className={styles.none}>{d.none}</span>
            )}
          </dd>
        </dl>
        {anyTentative && onConfirm && <p className={styles.help}>{d.tentativeHelp}</p>}
        {summary.length === 0 && onConfirm && <p className={styles.help}>{d.stateHelp}</p>}
      </div>
    </aside>
  );
}
