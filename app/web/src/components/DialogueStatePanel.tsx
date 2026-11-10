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
}

// The conditions the dialogue holds across turns: the part a plain chat loses when it re-reads the history.
// Conditions read from free text are tentative (dashed) until the user confirms them.
export default function DialogueStatePanel({ state, onConfirm, onRemove, onConfirmRelation, disabled }: Props) {
  const { t } = useI18n();
  const d = t.dialogue;
  const anchor = state.anchors.map((game) => game.name).join(", ");
  const tentative = new Set(state.tentative ?? []);
  const anyTentative = tentative.size > 0 || (state.tentative_relation ?? false);

  function pill(attribute: Attribute, kind: "want" | "avoid") {
    const isTentative = kind === "want" && tentative.has(attribute.key);
    const className = kind === "avoid" ? styles.avoid : isTentative ? styles.wantTentative : styles.want;
    return (
      <span key={attribute.key} className={className}>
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
    <aside className={styles.panel} aria-label={d.state}>
      <h2 className={styles.heading}>{d.state}</h2>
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
        <dd>{d.priceRange(state.min_price, state.max_price)}</dd>
        <dt>{d.anchor}</dt>
        <dd>
          {anchor ? (
            <>
              <span className={styles.anchor}>{anchor}</span>
              <span className={state.tentative_relation ? styles.relationTentative : styles.relation}>
                {d.relationName[state.relation ?? "none"]}
                {state.tentative_relation && <span className={styles.mark}>{d.tentative}</span>}
                {state.tentative_relation && onConfirmRelation && (
                  <button type="button" className={styles.confirm} onClick={onConfirmRelation} disabled={disabled}
                          title={d.confirm} aria-label={d.confirm}>✓</button>
                )}
              </span>
            </>
          ) : (
            <span className={styles.none}>{d.none}</span>
          )}
        </dd>
      </dl>
      {anyTentative && onConfirm && <p className={styles.help}>{d.tentativeHelp}</p>}
    </aside>
  );
}
