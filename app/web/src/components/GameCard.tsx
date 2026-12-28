import { useEffect, useState } from "react";
import type { CardStats, GameCardData } from "../types/card";
import type { CardActionKind } from "../types/dialogue";
import { useI18n } from "../i18n";
import { Dots } from "./ChatBubble";
import GameDrawer from "./GameDrawer";
import styles from "./GameCard.module.css";

interface Props {
  data: GameCardData;
  rank: number;
  devMode: boolean;
  onAction?: (action: CardActionKind) => void; // the live dialogue's next-step buttons; none without it
  writing?: boolean; // the LLM is still writing this game's reason
  layout?: "tile" | "row"; // row: the image on the left, for a list inside the conversation
}

const CHIPS_SHOWN = 3;
// Below this many rated reviews a share of thumbs up says little, so only the count is shown.
const MIN_REVIEWS_FOR_SHARE = 5;

export function formatPrice(price: number | null, currency: GameCardData["currency"], free: string,
                            unknown: string): string {
  if (price == null) return unknown;
  if (price === 0) return free;
  if (currency === "JPY") return `¥${Math.round(price).toLocaleString("ja-JP")}`;
  return `$${price.toFixed(2)}`;
}

export function StatsLine({ stats }: { stats: CardStats }) {
  const { t } = useI18n();
  const c = t.dialogue.card;
  const reviews = stats.reviews ?? 0;
  return (
    <div className={styles.stats}>
      {stats.players != null && <span>👥 {c.players(stats.players)}</span>}
      {stats.hours != null && <span>⏱ {c.hours(stats.hours)}</span>}
      {stats.reviews != null && (
        <span>
          {reviews === 0
            ? c.noReviews
            : stats.positive != null && reviews >= MIN_REVIEWS_FOR_SHARE
              ? `👍 ${c.positive(stats.positive, reviews)}`
              : `💬 ${c.reviewCount(reviews)}`}
        </span>
      )}
    </div>
  );
}

// A row needs room for the image beside the text: on a phone a row is a tile.
const NARROW = "(max-width: 640px)";

function useNarrow(): boolean {
  const [narrow, setNarrow] = useState(() => window.matchMedia(NARROW).matches);
  useEffect(() => {
    const query = window.matchMedia(NARROW);
    const update = () => setNarrow(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  return narrow;
}

export default function GameCard({ data, rank, devMode, onAction, writing = false, layout: wanted = "tile" }: Props) {
  const narrow = useNarrow();
  const layout = narrow ? "tile" : wanted;
  const { t } = useI18n();
  const c = t.dialogue.card;
  const [imageFailed, setImageFailed] = useState(false);
  const [allChips, setAllChips] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const highlight = devMode && data.target;
  const chips = allChips ? data.chips : data.chips.slice(0, CHIPS_SHOWN);

  const thumb = (
    <a className={styles.thumbLink} href={data.store_url} target="_blank" rel="noreferrer" title={t.openStore}>
      {imageFailed ? (
        <div className={styles.thumbPlaceholder} aria-hidden="true" />
      ) : (
        <img className={styles.thumb} src={data.image_url} alt={data.name} loading="lazy"
             onError={() => setImageFailed(true)} />
      )}
      <span className={styles.rank}>{rank}</span>
      {highlight && <span className={styles.targetBadge}>{t.dialogue.target}</span>}
      <span className={styles.price}>{formatPrice(data.price, data.currency, t.free, t.priceUnknown)}</span>
    </a>
  );
  const stats = data.stats && <StatsLine stats={data.stats} />;
  const details = (
    <button type="button" className={styles.details} onClick={() => setDrawer(true)}>
      <span aria-hidden="true">★</span>
      {c.details(data.readableReviews)}
      <span aria-hidden="true">›</span>
    </button>
  );
  const row = layout === "row";

  return (
    <article className={`${highlight ? styles.target : styles.card} ${row ? styles.row : ""}`}
             style={{ animationDelay: `${(rank - 1) * 60}ms` }}>
      {/* a row keeps the image, the numbers and the details button in a column on the left */}
      {row ? <div className={styles.aside}>{thumb}{stats}{details}</div> : thumb}

      <div className={styles.body}>
        <a className={styles.title} href={data.store_url} target="_blank" rel="noreferrer" title={data.name}>
          {data.name}
        </a>
        {(data.meta.length > 0 || (devMode && data.devNote)) && (
          <div className={styles.meta}>
            {data.meta.map((item) => <span key={item}>{item}</span>)}
            {devMode && data.devNote && <span className={styles.dev}>{data.devNote}</span>}
          </div>
        )}

        {data.checks.length > 0 && (
          <ul className={styles.checks}>
            {data.checks.map((check, i) => (
              <li key={i} className={check.ok ? styles.ok : styles.ng}
                  title={check.tentative ? c.tentativeTitle : undefined}>
                <span aria-hidden="true">{check.ok ? "✓" : "✗"}</span>
                {check.label}
                {check.tentative && <span className={styles.tentative}>{c.tentative}</span>}
              </li>
            ))}
          </ul>
        )}

        {writing ? (
          <p className={styles.reasonWriting}>{c.writing}<Dots /></p>
        ) : (
          data.reason && <p className={styles.reason}>{data.reason}</p>
        )}

        {data.chips.length > 0 && (
          <div className={styles.chips}>
            {chips.map((chip, i) => (
              <span key={`${chip.kind}-${chip.value}-${i}`} className={styles[`chip_${chip.tone}`]}>
                <span className={styles.chipKind}>{chip.kind}</span>
                <span>{chip.value}</span>
                {devMode && chip.weight != null && <span className={styles.chipWeight}>{chip.weight.toFixed(2)}</span>}
              </span>
            ))}
            {data.chips.length > CHIPS_SHOWN && (
              <button type="button" className={styles.moreChips} onClick={() => setAllChips(!allChips)}>
                {allChips ? t.dialogue.showLess : t.dialogue.showAll(data.chips.length)}
              </button>
            )}
          </div>
        )}

        {!row && stats}

        {data.tags.length > 0 && (
          <div className={styles.tags}>
            {data.tags.map((tag) => <span key={tag}>{tag}</span>)}
          </div>
        )}

        {(!row || onAction) && (
          <div className={styles.footer}>
            {!row && details}
            {onAction && (
              <div className={styles.actions}>
                <button type="button" onClick={() => onAction("similar")}>
                  <span aria-hidden="true">≈</span>{c.like}
                </button>
                <button type="button" onClick={() => onAction("same_developer")}>
                  <span aria-hidden="true">⌂</span>{c.sameDeveloper}
                </button>
                <button type="button" className={styles.reject} onClick={() => onAction("reject")}>
                  <span aria-hidden="true">✕</span>{c.notThis}
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {drawer && <GameDrawer data={data} onClose={() => setDrawer(false)} />}
    </article>
  );
}
