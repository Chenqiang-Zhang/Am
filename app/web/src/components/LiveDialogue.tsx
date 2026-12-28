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
  Explanation,
  Relaxation,
} from "../types/dialogue";
import { useI18n } from "../i18n";
import ChatBubble, { ThinkingBubble } from "./ChatBubble";
import DialogueStatePanel from "./DialogueStatePanel";
import GameCard from "./GameCard";
import { cardFromCandidate } from "./cardData";
import Mascot from "./Mascot";
import QuestionWhy from "./QuestionWhy";
import { stateChanges, type StateChange } from "./stateChanges";
import styles from "../pages/DialoguePage.module.css";

const ANSWERS: Answer[] = ["yes", "no", "no_preference"];
const FIRST_CARDS = 3; // the games with reasons; the rest open on demand, so the question stays near the reply
const EXAMPLE_ICONS = ["👻", "🧩", "💰"];
const EMPTY_STATE: DialogueState = { include: [], exclude: [], anchors: [], relation: null, max_price: null, min_price: null };

type Input = Omit<DialogueTurnRequest, "lang" | "state" | "wishes" | "dialogue_id" | "last">;

interface LiveTurn {
  said: string; // the user's bubble: what they typed, or what their button means
  turn: DialogueTurn;
  changes: StateChange[]; // how the conditions moved from the turn before
}

interface Pending {
  said: string;
  steps: string[];
}

interface Props {
  devMode: boolean;
  heroEntrance?: boolean;
  modes: ReactNode; // the live / replay switch, in the toolbar
}

// The turn with the reasons that came; the games without one fall back to the template sentence.
function withReasons(item: LiveTurn, written: Record<string, Explanation>): LiveTurn {
  if (!item.turn.explaining?.length) return item;
  const candidates = item.turn.candidates.map(
    (game) => (written[game.appid] ? { ...game, explanation: written[game.appid] } : game));
  return { ...item, turn: { ...item.turn, candidates, explaining: [] } };
}

// A real dialogue with POST /dialogue/turn/stream. The browser keeps the server's state and sends it back each turn.
export default function LiveDialogue({ devMode, heroEntrance = false, modes }: Props) {
  const { t, lang } = useI18n();
  const d = t.dialogue;
  const [turns, setTurns] = useState<LiveTurn[]>([]);
  const [serverState, setServerState] = useState<unknown>(undefined);
  // the state before the last turn: the server goes back to it when the user says it was misread
  const [stateBefore, setStateBefore] = useState<unknown>(undefined);
  const [wishes, setWishes] = useState<unknown>(undefined); // what the user typed so far, kept for the server too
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
  const streamRef = useRef<AbortController | null>(null); // the last turn's request, whose reasons may still come

  useEffect(() => () => streamRef.current?.abort(), []);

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
    streamRef.current?.abort(); // reasons nobody waits for any more
    const stream = new AbortController();
    streamRef.current = stream;
    setTurns((prev) => prev.map((item) => withReasons(item, {})));
    setPending({ said, steps: body.text ? d.thinkingText : d.thinkingAnswer });
    setError(null);
    try {
      const last = latest && {
        said: latest.said,
        question: latest.turn.question?.key ?? null,
        instead: latest.turn.instead ?? null,
        covered: latest.turn.covered?.find((c) => c.word === latest.turn.instead)?.tags.map((tag) => tag.key) ?? [],
        state: stateBefore ?? null,
      };
      const { response: res, reasons } = await dialogueTurn(
        { ...body, state: serverState, wishes, dialogue_id: dialogueId, last, lang }, stream);
      // after a correction the conditions are those of `stateBefore` again; the misread ones must not come back. The
      // same word said again is still the last turn's, so a later correction must go back to before it.
      if (!res.turn.user.undone && !res.turn.user.repeated) setStateBefore(serverState);
      setServerState(res.state);
      setWishes(res.wishes);
      setDialogueId(res.dialogue_id);
      setRetriever(res.retriever);
      setTurns((prev) => {
        const before = prev[prev.length - 1]?.turn.state ?? EMPTY_STATE;
        return [...prev, { said, turn: res.turn, changes: stateChanges(before, res.turn.state, d) }];
      });
      if (typed) setInput("");
      if (res.turn.explaining?.length) {
        reasons.then((written) => {
          if (stream.signal.aborted) return;
          setTurns((prev) => prev.map((item, i) => (i === prev.length - 1 ? withReasons(item, written) : item)));
        });
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setPending(null);
    }
  }

  function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const text = input.trim();
    if (!text) return;
    send({ text }, text, true); // the server reads whether it answers the question, corrects or adds something
  }

  function reset() {
    streamRef.current?.abort();
    setTurns([]);
    setServerState(undefined);
    setStateBefore(undefined);
    setWishes(undefined);
    setDialogueId(undefined);
    setError(null);
    setInput("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  const onAnswer = (q: Attribute, answer: Answer) => send({ answer: { key: q.key, answer } }, d.answers[answer]);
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
              <span className={styles.dockText}>{latest.turn.reply?.ask ?? d.question(question)}</span>
              <span className={styles.dockJump} aria-hidden="true">↓</span>
            </button>
            <div className={styles.dockAnswers}>
              {ANSWERS.map((answer) => (
                <button key={answer} type="button" className={styles[`answer_${answer}`]}
                        onClick={() => onAnswer(question, answer)}>
                  {d.answers[answer]}
                </button>
              ))}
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
  onAnswer: (question: Attribute, answer: Answer) => void;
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
  const cards = allCards ? turn.candidates : turn.candidates.slice(0, FIRST_CARDS);
  const hidden = turn.candidates.length - cards.length;
  const user = turn.user;
  const readSomething = user.include.length + user.exclude.length + user.anchors.length > 0 || user.max_price != null;
  const reply = turn.reply;
  const unmatched = !reply && user.text && (user.unmatched?.length ?? 0) > 0;
  const readNothing = !reply && user.text && !readSomething && (user.unmatched?.length ?? 0) === 0;
  const introAvatar = !unmatched && !readNothing;

  return (
    <div className={styles.turn}>
      <ChatBubble role="user" content={said} />
      <ChangeChips changes={changes} />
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
                {cards.map((game, i) => (
                  <GameCard key={game.appid} data={cardFromCandidate(game, i + 1, t, devMode)} rank={i + 1}
                            devMode={devMode} layout="row" writing={turn.explaining?.includes(game.appid)}
                            onAction={latest ? (action) => onCard(game, action) : undefined} />
                ))}
              </div>
              {hidden > 0 && (
                <button type="button" className={styles.more} onClick={() => setAllCards(true)}>
                  <span className={styles.moreLabel}>{d.showMore(hidden)} ▾</span>
                  <span className={styles.moreNames}>
                    {turn.candidates.slice(FIRST_CARDS).map((g) => g.name).join(" · ")}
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
                      content={reply?.ask ?? d.question(turn.question)}>
            {latest && (
              <>
                <div className={styles.answerRow}>
                  {ANSWERS.map((answer) => (
                    <button key={answer} type="button" className={styles[`answer_${answer}`]}
                            onClick={() => onAnswer(turn.question as Attribute, answer)}>
                      {d.answers[answer]}
                    </button>
                  ))}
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
