import { useMemo, useState, type ReactNode } from "react";
import mock from "../mocks/dialogues.json";
import type { Answer, DialogueTurn, RecordedDialogue } from "../types/dialogue";
import { useI18n } from "../i18n";
import ChatBubble from "../components/ChatBubble";
import GameCard from "../components/GameCard";
import { cardFromCandidate } from "../components/cardData";
import DialogueStatePanel from "../components/DialogueStatePanel";
import LiveDialogue from "../components/LiveDialogue";
import type { PageControls } from "../components/PageHeader";
import QuestionWhy from "../components/QuestionWhy";
import styles from "./DialoguePage.module.css";

const DIALOGUES = (mock as { dialogues: RecordedDialogue[] }).dialogues;
const ANSWERS: Answer[] = ["yes", "no", "no_preference"];

type Mode = "live" | "replay";

interface Props extends PageControls {
  heroEntrance?: boolean;
  shown: boolean; // false while another tab of the page is open: the conversation goes on behind it
}

// The dialogue tab: a real dialogue with the API, or, in the developer view only, a replay of dialogues recorded for
// the evaluation.
export default function DialoguePage({ heroEntrance = false, shown, ...controls }: Props) {
  const { devMode } = controls;
  const { t } = useI18n();
  const d = t.dialogue;
  const [mode, setMode] = useState<Mode>("live");

  // Leaving the developer view leaves the replay too, so turning the view on again never replaces a talk under way.
  if (!devMode && mode !== "live") {
    setMode("live");
  }

  const modes = devMode && (
    <div className={styles.modes} role="tablist">
      {(["live", "replay"] as Mode[]).map((m) => (
        <button key={m} type="button" role="tab" aria-selected={mode === m}
                className={mode === m ? styles.modeActive : styles.mode} onClick={() => setMode(m)}>
          {m === "live" ? d.modeLive : d.modeReplay}
        </button>
      ))}
    </div>
  );

  return (
    <div className={styles.page} hidden={!shown}>
      {mode === "live"
        ? <LiveDialogue devMode={devMode} shown={shown} heroEntrance={heroEntrance} modes={modes} />
        : <ReplayDialogue devMode={devMode} modes={modes} />}
    </div>
  );
}

// Replays recorded dialogues turn by turn, with the simulated user's answers.
function ReplayDialogue({ devMode, modes }: { devMode: boolean; modes: ReactNode }) {
  const { t } = useI18n();
  const d = t.dialogue;
  const [index, setIndex] = useState(0);
  const [shown, setShown] = useState(1);

  const dialogue = DIALOGUES[index];
  const turns = dialogue?.turns ?? [];
  const visible = turns.slice(0, shown);
  const current = visible[visible.length - 1];

  const options = useMemo(
    () =>
      DIALOGUES.map((item, i) => ({
        i,
        label: `${i + 1}. ${d.relationName[item.relation ?? "none"]}${item.anchor ? `（${item.anchor.name}）` : ""}`
          + (devMode ? ` → ${item.target.name}` : ""),
      })),
    [d, devMode],
  );

  function choose(i: number) {
    setIndex(i);
    setShown(1);
  }

  if (!dialogue || !current) {
    return null;
  }

  return (
    <>
      <div className={styles.toolbar}>{modes}</div>
      <p className={styles.note}>{d.replayNote}</p>

      <div className={styles.replayBar}>
        <label className={styles.pick}>
          <span>{d.pick}</span>
          <select value={index} onChange={(e) => choose(Number(e.target.value))}>
            {options.map((option) => (
              <option key={option.i} value={option.i}>{option.label}</option>
            ))}
          </select>
        </label>
        <div className={styles.stepper}>
          <button type="button" onClick={() => setShown(shown - 1)} disabled={shown <= 1}>{d.prev}</button>
          <span className={styles.turnOf}>{d.turnOf(shown, turns.length)}</span>
          <button type="button" className={styles.next} onClick={() => setShown(shown + 1)}
                  disabled={shown >= turns.length}>
            {d.next}
          </button>
        </div>
      </div>

      <div className={styles.layout}>
        <section className={styles.conversation}>
          <ChatBubble role="assistant" content={t.greeting} avatar />
          {visible.map((turn, i) => (
            <Turn key={`${dialogue.id}-${turn.turn}`} turn={turn} latest={i === visible.length - 1}
                  last={turn.turn === turns.length} devMode={devMode} />
          ))}
        </section>
        <div className={styles.side}>
          <DialogueStatePanel state={current.state} />
        </div>
      </div>
      <div className={styles.replayGap} />
    </>
  );
}

interface TurnProps {
  turn: DialogueTurn;
  latest: boolean;
  last: boolean;
  devMode: boolean;
}

function Turn({ turn, latest, last, devMode }: TurnProps) {
  const { t } = useI18n();
  const d = t.dialogue;
  const [expanded, setExpanded] = useState(false);
  const open = latest || expanded;

  const said = turn.user.answer
    ? turn.user.answer.answer && d.answers[turn.user.answer.answer]
    : turn.turn === 1
      ? d.opening(turn.user.include.map((a) => a.label), turn.user.anchors[0]?.name ?? null, turn.user.relation)
      : null;

  return (
    <div className={styles.turn}>
      {said && <ChatBubble role="user" content={said} />}

      <ChatBubble role="assistant" avatar content={d.listIntro(turn.candidates.length)} />
      {open ? (
        <div className={styles.cards}>
          <div className={styles.list}>
            {turn.candidates.map((game, i) => (
              <GameCard key={game.appid} data={cardFromCandidate(game, i + 1, t, devMode)} rank={i + 1}
                        devMode={devMode} layout="row" />
            ))}
          </div>
        </div>
      ) : (
        <button type="button" className={styles.collapsed} onClick={() => setExpanded(true)}>
          <span className={styles.passed}>{d.passed}</span>
          <span className={styles.collapsedNames}>{turn.candidates.map((game) => game.name).join(" · ")}</span>
          <span className={styles.collapsedOpen} aria-hidden="true">▾</span>
        </button>
      )}
      {!latest && expanded && (
        <button type="button" className={styles.collapse} onClick={() => setExpanded(false)}>{d.showLess}</button>
      )}

      {turn.hit_rank != null && <ChatBubble role="user" content={d.listHit(turn.hit_rank)} />}

      {turn.question && (
        <ChatBubble role="assistant" avatar tone={latest ? "question" : "plain"} content={d.question(turn.question)}>
          {/* Only on the latest turn: on earlier ones the next turn's user bubble already shows the answer. */}
          {latest && (
            <div className={styles.answerRow} aria-label={d.simulatedAnswer}>
              <span className={styles.answerNote}>{d.simulatedAnswer}</span>
              {ANSWERS.map((answer) => (
                <span key={answer} className={answer === turn.answer ? styles.answerPicked : styles.answerShown}>
                  {d.answers[answer]}
                </span>
              ))}
            </div>
          )}
        </ChatBubble>
      )}
      {turn.question && turn.why && (
        <div className={styles.indented}>
          <QuestionWhy key={`${turn.turn}-${latest}`} question={turn.question} why={turn.why} initiallyOpen={latest} />
        </div>
      )}
      {!turn.question && turn.hit_rank == null && !last && <ChatBubble role="assistant" avatar content={d.stopped} />}
    </div>
  );
}
