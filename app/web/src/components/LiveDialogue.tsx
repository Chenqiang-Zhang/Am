import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiError, dialogueTurn } from "../api/client";
import type {
  Answer,
  Attribute,
  CardActionKind,
  DialogueCandidate,
  DialogueState,
  DialogueTurn,
  DialogueTurnRequest,
  Relaxation,
  ServerState,
} from "../types/dialogue";
import { useI18n } from "../i18n";
import ChatBubble, { ThinkingBubble } from "./ChatBubble";
import DialogueStatePanel from "./DialogueStatePanel";
import GameCard from "./GameCard";
import { cardFromCandidate, meetsAll } from "./cardData";
import { bareAnswer } from "./freeAnswer";
import Mascot from "./Mascot";
import QuestionWhy from "./QuestionWhy";
import { stateChanges, type StateChange } from "./stateChanges";
import styles from "../pages/DialoguePage.module.css";

const ANSWERS: Answer[] = ["yes", "no", "no_preference"];
const FIRST_CARDS = 3; // the games with reasons; the rest open on demand, so the question stays near the reply
const EXAMPLE_ICONS = ["👻", "🧩", "💰"];
const EMPTY_STATE: DialogueState = { include: [], exclude: [], anchors: [], relation: null, max_price: null, min_price: null };

type Input = Omit<DialogueTurnRequest, "lang" | "state" | "dialogue_id">;

interface LiveTurn {
  said: string; // the user's bubble: what they typed, or what their button means
  turn: DialogueTurn;
  changes: StateChange[]; // how the conditions moved from the turn before
}

interface Pending {
  said: string;
  steps: string[];
}

type DialogueText = ReturnType<typeof useI18n>["t"]["dialogue"];

// The question on screen in words: an offer always in the screen's own, so that it says what a yes does.
function questionText(turn: DialogueTurn, question: Attribute, d: DialogueText): string {
  return turn.offer ? d.offer(turn.offer, question.label) : turn.reply?.ask ?? d.question(question);
}

function AnswerButtons({ turn, question, onAnswer }: {
  turn: DialogueTurn;
  question: Attribute;
  onAnswer: (question: Attribute, answer: Answer, said: string) => void;
}) {
  const d = useI18n().t.dialogue;
  const offer = turn.offer;
  const answers = offer ? ANSWERS.filter((answer) => answer !== "no_preference") : ANSWERS;
  const label = (answer: Answer) =>
    !offer ? d.answers[answer] : answer === "yes" ? d.offerYes(offer, question.label) : d.offerNo;
  return (
    <>
      {answers.map((answer) => (
        <button key={answer} type="button" className={styles[`answer_${offer && answer === "no" ? "no_preference" : answer}`]}
                onClick={() => onAnswer(question, answer, label(answer))}>
          {label(answer)}
        </button>
      ))}
    </>
  );
}

interface Props {
  devMode: boolean;
  heroEntrance?: boolean;
  modes: ReactNode; // the live / replay switch, in the toolbar
}

// A real dialogue with POST /dialogue/turn. The browser keeps the server's state and sends it back each turn.
export default function LiveDialogue({ devMode, heroEntrance = false, modes }: Props) {
  const { t, lang } = useI18n();
  const d = t.dialogue;
  const [turns, setTurns] = useState<LiveTurn[]>([]);
  const [serverState, setServerState] = useState<ServerState | undefined>(undefined);
  const [dialogueId, setDialogueId] = useState<string | undefined>(undefined);
  const [pending, setPending] = useState<Pending | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [retriever, setRetriever] = useState<string | null>(null);
  const turnRefs = useRef<(HTMLDivElement | null)[]>([]);
  const pendingRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const questionRef = useRef<HTMLDivElement | null>(null);
  const [questionInView, setQuestionInView] = useState(true);

  const loading = pending !== null;
  const latest = turns[turns.length - 1];
  const panelState = latest?.turn.state ?? EMPTY_STATE;
  const question = !loading ? latest?.turn.question ?? null : null;
  const changed = useMemo(
    () => new Set(loading ? [] : (latest?.changes ?? []).map((change) => change.key)),
    [latest, loading],
  );

  // A new turn: show it from its start (the user's words, then the reply), not from the bottom of the page.
  useEffect(() => {
    if (turns.length === 0) return;
    turnRefs.current[turns.length - 1]?.scrollIntoView({ behavior: "smooth", block: "start" });
    if (window.matchMedia("(pointer: fine)").matches) inputRef.current?.focus({ preventScroll: true });
  }, [turns.length]);

  useEffect(() => {
    if (pending) pendingRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [pending]);

  // While the question is off screen (above or below the games), its answers wait above the input.
  useEffect(() => {
    const element = questionRef.current;
    setQuestionInView(true);
    if (!element || !question) return;
    const observer = new IntersectionObserver(([entry]) => setQuestionInView(entry.isIntersecting),
                                              { rootMargin: "0px 0px -140px 0px", threshold: 0.5 });
    observer.observe(element);
    return () => observer.disconnect();
  }, [question, turns.length]);

  async function send(body: Input, said: string, typed = false) {
    if (loading) return;
    setPending({ said, steps: body.text ? d.thinkingText : d.thinkingAnswer });
    setError(null);
    try {
      const res = await dialogueTurn({ ...body, state: serverState, dialogue_id: dialogueId, lang });
      setServerState(res.state);
      setDialogueId(res.dialogue_id);
      setRetriever(res.retriever);
      setTurns((prev) => {
        const before = prev[prev.length - 1]?.turn.state ?? EMPTY_STATE;
        return [...prev, { said, turn: res.turn, changes: stateChanges(before, res.turn.state, d) }];
      });
      if (typed) setInput("");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setPending(null);
    }
  }

  // A message that is exactly an answer word ("はい", "どっちでも", "no") answers the question on screen, as its
  // button does. Anything else goes whole, as text: the server reads it with the question and the last turns in view.
  function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const text = input.trim();
    if (!text) return;
    const answer = question ? bareAnswer(text) : null;
    if (question && answer) send({ answer: { key: question.key, answer } }, text, true);
    else send({ text }, text, true);
  }

  function reset() {
    setTurns([]);
    setServerState(undefined);
    setDialogueId(undefined);
    setError(null);
    setInput("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  const onAnswer = (q: Attribute, answer: Answer, said: string) => send({ answer: { key: q.key, answer } }, said);
  const onCard = (game: DialogueCandidate, action: CardActionKind) =>
    send({ card: { appid: game.appid, action } }, d.cardSaid[action](game.name));
  const onConfirm = (a: Attribute) => send({ confirm: [a.key] }, d.confirmSaid([a.label]));
  const onRemove = (a: Attribute) => send({ remove: [a.key] }, d.removeSaid([a.label]));
  const onConfirmRelation = () => send({ confirm_relation: true }, d.confirmRelationSaid);
  const onRelax = (r: Relaxation) => {
    if (r.kind === "budget") send({ clear_budget: true }, d.clearBudgetSaid);
    else if (r.kind === "anchor") send({ clear_anchor: true }, d.clearAnchorSaid);
    else if (r.attribute) send({ remove: [r.attribute.key] }, d.removeSaid([r.attribute.label]));
  };

  const started = turns.length > 0 || loading;

  return (
    <>
      <div className={styles.toolbar}>
        {modes}
        <div className={styles.toolbarEnd}>
          {devMode && retriever && <span className={styles.devTag}>retriever: {retriever}</span>}
          {turns.length > 0 && (
            <button className={styles.newChat} type="button" onClick={reset} disabled={loading}>
              <span aria-hidden="true">＋</span>
              {d.newChat}
            </button>
          )}
        </div>
      </div>

      <div className={styles.layout}>
        <section className={styles.conversation} aria-live="polite">
          {!started ? (
            <div className={styles.welcome}>
              <Mascot variant="hero" entering={heroEntrance} />
              <h2 className={styles.welcomeTitle}>{d.welcomeTitle}</h2>
              <p className={styles.welcomeBody}>{d.welcomeBody}</p>
              <p className={styles.examplesLabel}>{d.examplesLabel}</p>
              <div className={styles.examples}>
                {d.examples.map((example, i) => (
                  <button key={example} type="button" className={styles.example}
                          onClick={() => send({ text: example }, example)}>
                    <span className={styles.exampleIcon} aria-hidden="true">{EXAMPLE_ICONS[i] ?? "🎮"}</span>
                    <span>{example}</span>
                    <span className={styles.exampleGo} aria-hidden="true">→</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <ChatBubble role="assistant" content={t.greeting} avatar />
          )}

          {turns.map((item, i) => (
            <div key={`${dialogueId}-${i}`} ref={(el) => { turnRefs.current[i] = el; }} className={styles.turnAnchor}>
              <LiveTurnView item={item} latest={i === turns.length - 1 && !loading} devMode={devMode}
                            onAnswer={onAnswer} onCard={onCard} onRelax={onRelax}
                            questionRef={i === turns.length - 1 ? questionRef : undefined} />
            </div>
          ))}
          {pending && (
            <div ref={pendingRef} className={styles.pending}>
              <ChatBubble role="user" content={pending.said} />
              <ThinkingBubble steps={pending.steps} />
            </div>
          )}
          {error && <div className={styles.error} role="alert">{error}</div>}
        </section>
        <div className={styles.side}>
          <DialogueStatePanel state={panelState} onConfirm={onConfirm} onRemove={onRemove}
                              onConfirmRelation={onConfirmRelation} disabled={loading} changed={changed} />
        </div>
      </div>

      <form className={styles.inputBar} onSubmit={onSubmit}>
        {question && !questionInView && latest && (
          <div className={styles.dock}>
            <button type="button" className={styles.dockQuestion}
                    onClick={() => questionRef.current?.scrollIntoView({ behavior: "smooth", block: "center" })}>
              <Mascot variant="avatar" />
              <span className={styles.dockText}>{questionText(latest.turn, question, d)}</span>
              <span className={styles.dockJump} aria-hidden="true">↓</span>
            </button>
            <div className={styles.dockAnswers}>
              <AnswerButtons turn={latest.turn} question={question} onAnswer={onAnswer} />
            </div>
          </div>
        )}
        <div className={question ? styles.inputBoxAsking : styles.inputBox}>
          <input ref={inputRef} className={styles.input} type="text" value={input} maxLength={300}
                 onChange={(e) => setInput(e.target.value)}
                 placeholder={question ? d.answerPlaceholder : d.livePlaceholder}
                 aria-label="message" disabled={loading} />
          <button className={styles.send} type="submit" disabled={loading || !input.trim()} aria-label={t.send}
                  title={t.send}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4"
                 strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M5 12h14M13 6l6 6-6 6" />
            </svg>
          </button>
        </div>
      </form>
    </>
  );
}

function ChangeChips({ changes }: { changes: StateChange[] }) {
  if (changes.length === 0) return null;
  return (
    <ul className={styles.changes}>
      {changes.map((change) => (
        <li key={`${change.key}-${change.tone}`} className={styles[`change_${change.tone}`]}>
          {change.text}
          {change.tentative && <span className={styles.changeMark}>{change.tentative}</span>}
        </li>
      ))}
    </ul>
  );
}

interface TurnProps {
  item: LiveTurn;
  latest: boolean;
  devMode: boolean;
  onAnswer: (question: Attribute, answer: Answer, said: string) => void;
  onCard: (game: DialogueCandidate, action: CardActionKind) => void;
  onRelax: (relaxation: Relaxation) => void;
  questionRef?: React.MutableRefObject<HTMLDivElement | null>;
}

function LiveTurnView({ item, latest, devMode, onAnswer, onCard, onRelax, questionRef }: TurnProps) {
  const { t } = useI18n();
  const d = t.dialogue;
  const { said, turn, changes } = item;
  const [expanded, setExpanded] = useState(false);
  const [allCards, setAllCards] = useState(false);
  const open = latest || expanded;
  // the games that meet every condition first, then those that meet only some, under a heading of their own
  const met = turn.candidates.filter(meetsAll);
  const games = [...met, ...turn.candidates.filter((game) => !meetsAll(game))];
  const partial = games.length - met.length;
  const cards = allCards ? games : games.slice(0, FIRST_CARDS);
  const hidden = games.length - cards.length;
  const list = (from: number, to: number) => cards.slice(from, to).map((game, i) => (
    <GameCard key={game.appid} data={cardFromCandidate(game, from + i + 1, t, devMode)} rank={from + i + 1}
              devMode={devMode} layout="row" onAction={latest ? (action) => onCard(game, action) : undefined} />
  ));
  const user = turn.user;
  // a condition added, dropped or turned round, a budget named or dropped, or the message read as the answer
  const readSomething =
    user.include.length + user.exclude.length + user.anchors.length + (user.removed?.length ?? 0)
      + (user.reversed?.length ?? 0) + (user.dropped_anchors?.length ?? 0) > 0
    || user.max_price != null || user.min_price != null || !!user.cleared_budget || !!user.answer;
  const reply = turn.reply;
  const fallback = !reply && !!user.fallback; // the server could not read the message: nothing changed
  const unmatched = !user.fallback && user.text && (user.unmatched?.length ?? 0) > 0; // the reply leaves these to us
  const readNothing = !reply && !fallback && user.text && !readSomething && (user.unmatched?.length ?? 0) === 0;
  const introAvatar = !fallback && !unmatched && !readNothing;

  return (
    <div className={styles.turn}>
      <ChatBubble role="user" content={said} />
      <ChangeChips changes={changes} />
      {fallback && <ChatBubble role="assistant" avatar content={d.readFailed} />}
      {unmatched && <ChatBubble role="assistant" avatar content={d.unmatched(user.unmatched ?? [])} />}
      {readNothing && <ChatBubble role="assistant" avatar content={d.readNothing} />}

      {turn.candidates.length === 0 ? (
        <>
          <ChatBubble role="assistant" avatar={introAvatar}
                      content={reply?.intro ?? ((turn.relax?.length ?? 0) > 0 ? d.relaxIntro : d.relaxNone)} />
          {latest && (turn.relax?.length ?? 0) > 0 && (
            <div className={styles.choices}>
              {turn.relax?.map((r) => (
                <button key={`${r.kind}-${r.key ?? ""}`} type="button" className={styles.choice}
                        onClick={() => onRelax(r)}>
                  {d.relaxOption(
                    r.kind === "budget" ? d.relaxBudget : r.kind === "anchor" ? d.relaxAnchor : `「${r.attribute?.label}」`,
                    r.count, r.capped)}
                </button>
              ))}
            </div>
          )}
        </>
      ) : (
        <>
          <ChatBubble role="assistant" avatar={introAvatar} content={reply?.intro ?? d.listIntro(turn.candidates.length)} />
          {open ? (
            <div className={styles.cards}>
              <div className={styles.list}>
                {partial > 0 && (met.length > 0
                  ? <h3 className={styles.part}>{d.allMet(met.length)}</h3>
                  : <p className={styles.partNote}>{d.noneMetAll}</p>)}
                {list(0, met.length)}
                {cards.length > met.length && partial > 0 && <h3 className={styles.partSome}>{d.someMet(partial)}</h3>}
                {list(met.length, games.length)}
              </div>
              {hidden > 0 && (
                <button type="button" className={styles.more} onClick={() => setAllCards(true)}>
                  <span className={styles.moreLabel}>{d.showMore(hidden, Math.min(partial, hidden))} ▾</span>
                  <span className={styles.moreNames}>
                    {games.slice(FIRST_CARDS).map((g) => g.name).join(" · ")}
                  </span>
                </button>
              )}
              {!latest && expanded && (
                <button type="button" className={styles.collapse} onClick={() => setExpanded(false)}>{d.showLess}</button>
              )}
            </div>
          ) : (
            <button type="button" className={styles.collapsed} onClick={() => setExpanded(true)}>
              <span className={styles.passed}>{d.passed}</span>
              <span className={styles.collapsedNames}>{turn.candidates.map((game) => game.name).join(" · ")}</span>
              <span className={styles.collapsedOpen} aria-hidden="true">▾</span>
            </button>
          )}
        </>
      )}

      {turn.question && (
        <div ref={questionRef} className={styles.questionAnchor}>
          <ChatBubble role="assistant" avatar tone={latest ? "question" : "plain"}
                      content={questionText(turn, turn.question, d)}>
            {latest && (
              <>
                <div className={styles.answerRow}>
                  <AnswerButtons turn={turn} question={turn.question} onAnswer={onAnswer} />
                </div>
                <p className={styles.answerHint}>{d.answerHint}</p>
              </>
            )}
          </ChatBubble>
        </div>
      )}
      {turn.question && turn.why && latest && (
        <div className={styles.indented}>
          <QuestionWhy key={`${turn.turn}-${latest}`} question={turn.question} why={turn.why} initiallyOpen={false} />
        </div>
      )}
      {!turn.question && latest && turn.candidates.length > 0 && (
        <ChatBubble role="assistant" avatar content={d.noMoreQuestions} />
      )}
    </div>
  );
}
