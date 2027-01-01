import { useEffect, useState } from "react";
import type { ReviewItem } from "../types/recommend";
import { useI18n } from "../i18n";
import { fetchReviews } from "../api/client";
import styles from "./ReviewList.module.css";

interface Props {
  appid: string;
  reviewCount: number;
}

type Status = "loading" | "done" | "error";

// The game panel shows the most helpful ones first and at most this many.
const PANEL_LIMIT = 20;

export default function ReviewList({ appid, reviewCount }: Props) {
  const { t } = useI18n();
  const [status, setStatus] = useState<Status>("loading");
  const [reviews, setReviews] = useState<ReviewItem[]>([]);

  useEffect(() => {
    fetchReviews(appid, Math.min(reviewCount, PANEL_LIMIT))
      .then((data) => {
        setReviews(data.reviews);
        setStatus("done");
      })
      .catch(() => setStatus("error"));
  }, [appid, reviewCount]);

  if (status === "loading") return <p className={styles.loading}>{t.loading}</p>;
  if (status === "error") return <p className={styles.error}>{t.reviewsError}</p>;
  if (reviews.length === 0) return <p className={styles.empty}>{t.noReviews}</p>;
  return (
    <>
      <p className={styles.count}>{t.reviewsShown(reviews.length, reviewCount)}</p>
      <ul className={styles.list} aria-label={t.reviews}>
        {reviews.map((r, i) => (
          <ReviewRow key={i} review={r} />
        ))}
      </ul>
    </>
  );
}

function ReviewRow({ review }: { review: ReviewItem }) {
  const { t, lang } = useI18n();
  const [original, setOriginal] = useState(false);
  const japanese = lang === "ja" ? review.text_ja : null;
  return (
    <li className={styles.item}>
      <div className={styles.itemHead}>
        {review.recommended != null && (
          <span className={review.recommended ? styles.badge : `${styles.badge} ${styles.against}`}>
            {review.recommended ? t.recommended : t.notRecommended}
          </span>
        )}
        {review.hours != null && <span className={styles.helpful}>{t.played(review.hours)}</span>}
        {(review.votes_up ?? 0) > 0 && <span className={styles.helpful}>{t.votesUp(review.votes_up!)}</span>}
      </div>
      <p className={styles.reviewText}>{japanese && !original ? japanese : review.text}</p>
      {japanese && (
        <p className={styles.translated}>
          {original ? t.originalText : t.machineTranslated}
          <button type="button" className={styles.switchText} onClick={() => setOriginal(!original)}>
            {original ? t.showTranslation : t.showOriginal}
          </button>
        </p>
      )}
    </li>
  );
}
