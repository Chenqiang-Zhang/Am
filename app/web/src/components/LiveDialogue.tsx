import { useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { ApiError, dialogueStream } from "../api/client";
import type {
  Answer,
  Attribute,
  CardActionKind,
  DialogueCandidate,
  DialogueEvent,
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
import { loadTalk, saveTalk } from "./savedTalk";
import { stateChanges, type StateChange } from "./stateChanges";
import styles from "../pages/DialoguePage.module.css";

const ANSWERS: Answer[] = ["yes", "no", "no_preference"];
const FIRST_CARDS = 5; // the games with reasons (TOP in app/api/dialogue_select.py); the rest open on demand, so the question stays near the reply
const EXAMPLE_ICONS = ["👻", "🧩", "💰"];
const EMPTY_STATE: DialogueState = { include: [], exclude: [], anchors: [], relation: null, max_price: null, min_price: null };

type Input = Omit<DialogueTurnRequest, "lang" | "state" | "dialogue_id">;

// A turn fills up as its parts arrive (DialogueEvent): the conditions, the reply and the games, the next question, the
// games' reasons.
export interface LiveTurn {
  said: string; // the user's bubble: what they typed, or what their button means
  typed: boolean;
  state: DialogueState | null; // the conditions after the message; null until it is read
  changes: StateChange[]; // how they moved from the turn before
  turn: DialogueTurn | null; // the reply, the games and the next question; null until they are there
  asking: boolean; // the next question is still being put in words
  writing: string[]; // the games whose reason is still being written
}

const WRITTEN = { asking: false, writing: [] }; // nothing more of the turn is to come

type DialogueText = ReturnType<typeof useI18n>["t"]["dialogue"];

// The question on screen in words: an offer always in the screen's own, so that it says what a yes does.
function questionText(turn: DialogueTurn, question: Attribute, d: DialogueText): string {
  if (!turn.offer) return turn.reply?.ask ?? d.question(question);
  const covered = turn.covered?.some((cover) => cover.word === turn.offer?.words);
  return covered ? d.offerCovered(question.label) : d.offer(turn.offer, question.label);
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
  shown: boolean; // false while another tab of the page is open
  heroEntrance?: boolean;
  modes: ReactNode; // the live / replay switch, in the toolbar
}

// A real dialogue with POST /dialogue/turn. The browser keeps the server's state and sends it back each turn.
export default function LiveDialogue({ devMode, shown, heroEntrance = false, modes }: Props) {
  const { t, lang } = useI18n();
  const d = t.dialogue;
  const [saved] = useState(loadTalk);
  const [turns, setTurns] = useState<LiveTurn[]>(saved?.turns ?? []);
  const [serverState, setServerState] = useState<ServerState | undefined>(saved?.serverState);
  const [dialogueId, setDialogueId] = useState<string | undefined>(saved?.dialogueId);
  const [chat, setChat] = useState(0); // counts the conversations, for the keys of their turns
  const [error, setError] = useState<string | null>(null);
  const [input, setInput] = useState(saved?.draft ?? "");
  const [retriever, setRetriever] = useState<string | null>(saved?.retriever ?? null);
  const turnRefs = useRef<(HTMLDivElement | null)[]>([]);
  const stream = useRef<AbortController | null>(null); // the turn whose parts are still coming
  const inputRef = useRef<HTMLInputElement>(null);
  const questionRef = useRef<HTMLDivElement | null>(null);
  const [questionInView, setQuestionInView] = useState(true);

  const latest: LiveTurn | undefined = turns[turns.length - 1];
  const loading = latest !== undefined && latest.turn === null; // the user waits for the answer
  const panelState = latest?.state ?? turns[turns.length - 2]?.state ?? EMPTY_STATE;
  const question = latest?.asking ? null : latest?.turn?.question ?? null;
  const changes = latest?.changes;
  const changed = useMemo(() => new Set((changes ?? []).map((change) => change.key)), [changes]);

  useEffect(() => {
    const done = turns.filter((turn) => turn.turn !== null).map((turn) => ({ ...turn, ...WRITTEN }));
    const waiting = turns[turns.length - 1];
    const draft = waiting?.turn === null && waiting.typed ? waiting.said : "";
    saveTalk(done.length > 0 ? { turns: done, serverState, dialogueId, retriever, draft } : null);
  }, [turns, serverState, dialogueId, retriever]);

  // A new message: bring it into view. Its answer: show the turn from its start (the user's words, then the reply),
  // not from the bottom of the page.
  useEffect(() => {
    if (turns.length === 0 || !shown) return;
    turnRefs.current[turns.length - 1]?.scrollIntoView({ behavior: "smooth", block: loading ? "nearest" : "start" });
    if (!loading && window.matchMedia("(pointer: fine)").matches) inputRef.current?.focus({ preventScroll: true });
  }, [turns.length, loading, shown]);

  useEffect(() => () => leave(), []);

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

  // Stops listening to the turn whose parts are still coming: the user goes on without its reasons.
  function leave() {
    const controller = stream.current;
    stream.current = null;
    controller?.abort();
  }

  async function send(body: Input, said: string, typed = false) {
    if (loading) return;
    leave();
    const controller = new AbortController();
    stream.current = controller;
    const before = latest?.state ?? EMPTY_STATE;
    const update = (change: (turn: LiveTurn) => Partial<LiveTurn>) =>
      setTurns((prev) => prev.map((turn, i) => (i === prev.length - 1 ? { ...turn, ...change(turn) } : turn)));
    let answered = false;

    function onEvent(event: DialogueEvent) {
      if (stream.current !== controller) return;
      if (event.event === "read") {
        update(() => ({ state: event.state, changes: stateChanges(before, event.state, d) }));
      } else if (event.event === "turn") {
        answered = true;
        setServerState(event.response.state);
        setDialogueId(event.response.dialogue_id);
        setRetriever(event.response.retriever);
        update(() => ({ turn: event.response.turn, asking: event.asking, writing: event.writing }));
      } else if (event.event === "ask") {
        update(({ turn }) => ({
          asking: false,
          turn: turn && { ...turn, reply: turn.reply && { ...turn.reply, ask: event.ask } },
        }));
      } else {
        update(({ turn, writing }) => ({
          writing: writing.filter((appid) => appid !== event.appid),
          turn: turn && {
            ...turn,
            candidates: turn.candidates.map((game) =>
              game.appid === event.appid ? { ...game, explanation: event.explanation } : game),
          },
        }));
      }
    }

    setError(null);
    if (typed) setInput("");
    setTurns((prev) => [
      ...prev.map((turn) => (turn.writing.length > 0 || turn.asking ? { ...turn, ...WRITTEN } : turn)),
      { said, typed: !!body.text, state: null, changes: [], turn: null, ...WRITTEN },
    ]);
    let failure: string | null = null;
    try {
      await dialogueStream({ ...body, state: serverState, dialogue_id: dialogueId, lang }, onEvent, controller);
      if (!answered) failure = d.noAnswer;
    } catch (e) {
      failure = e instanceof ApiError ? e.message : String(e);
    }
    if (stream.current !== controller) return; // the user has gone on
    stream.current = null;
    if (answered) {
      update(() => WRITTEN); // where the LLM's words did not come, the screen has its own
    } else {
      setTurns((prev) => prev.slice(0, -1));
      setError(failure);
      if (typed) setInput(said);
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
    leave();
    setTurns([]);
    setChat((count) => count + 1);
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
  const onClear = (what: "budget" | "anchor") =>
    what === "budget" ? send({ clear_budget: true }, d.clearBudgetSaid) : send({ clear_anchor: true }, d.clearAnchorSaid);
  const onRelax = (r: Relaxation) => {
    if (r.kind === "budget" || r.kind === "anchor") onClear(r.kind);
    else if (r.attribute) onRemove(r.attribute);
  };

  const started = turns.length > 0;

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
              <Speech text={d.welcomeTitle} typed={heroEntrance} />
              <Mascot variant="hero" entering={heroEntrance} />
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
            <div key={`${chat}-${i}`} ref={(el) => { turnRefs.current[i] = el; }} className={styles.turnAnchor}>
              <div className={styles.turn}>
                <ChatBubble role="user" content={item.said} />
                <ChangeChips changes={item.changes} />
                {item.turn ? (
                  <AnswerView turn={item.turn} asking={item.asking} writing={item.writing} devMode={devMode}
                              latest={i === turns.length - 1} onAnswer={onAnswer} onCard={onCard} onRelax={onRelax}
                              questionRef={i === turns.length - 1 ? questionRef : undefined} />
                ) : (
                  <ThinkingBubble step={item.typed && !item.state ? d.reading : d.searching} />
                )}
              </div>
            </div>
          ))}
          {error && <div className={styles.error} role="alert">{error}</div>}
        </section>
        <div className={styles.side}>
          <DialogueStatePanel state={panelState} onConfirm={onConfirm} onRemove={onRemove}
                              onConfirmRelation={onConfirmRelation} onClear={onClear} disabled={loading} changed={changed} />
        </div>
      </div>

      <form className={styles.inputBar} onSubmit={onSubmit}>
        {question && !questionInView && latest?.turn && (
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

// What the concierge says on the welcome screen. After it has run in, the words appear one letter at a time.
function Speech({ text, typed }: { text: string; typed: boolean }) {
  return (
    <h2 className={`${styles.speech} ${typed ? styles.speechTyped : ""}`} aria-label={text}>
      <span aria-hidden="true">
        {typed
          ? [...text].map((letter, i) => <span key={i} style={{ "--i": i } as CSSProperties}>{letter}</span>)
          : text}
      </span>
    </h2>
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

interface AnswerProps {
  turn: DialogueTurn;
  asking: boolean;
  writing: string[];
  latest: boolean;
  devMode: boolean;
  onAnswer: (question: Attribute, answer: Answer, said: string) => void;
  onCard: (game: DialogueCandidate, action: CardActionKind) => void;
  onRelax: (relaxation: Relaxation) => void;
  questionRef?: React.MutableRefObject<HTMLDivElement | null>;
}

// The system's side of a turn: its words, the games, and the next question.
function AnswerView({ turn, asking, writing, latest, devMode, onAnswer, onCard, onRelax, questionRef }: AnswerProps) {
  const { t } = useI18n();
  const d = t.dialogue;
  const [expanded, setExpanded] = useState(false);
  const [allCards, setAllCards] = useState(false);
  const open = latest || expanded;
  // the LLM's picks first, then the other games that meet every condition, then those that meet only some
  const picks = turn.candidates.filter((game) => turn.selected?.includes(game.appid));
  const others = turn.candidates.filter((game) => !turn.selected?.includes(game.appid));
  const met = others.filter(meetsAll);
  const games = [...picks, ...met, ...others.filter((game) => !meetsAll(game))];
  const partial = others.length - met.length;
  const metEnd = picks.length + met.length;
  const headed = picks.length > 0 || partial > 0;
  // the reply counts the games that meet every condition, and the cards also show close ones: say so
  const close = games.filter((game) => !meetsAll(game)).length;
  const pickedClose = picks.filter((game) => !meetsAll(game)).length;
  const partialNote = turn.reply && close > 0 && close < games.length ? d.closeOnes(close) : "";
  const cards = allCards ? games : games.slice(0, FIRST_CARDS);
  const hidden = games.length - cards.length;
  const list = (from: number, to: number) => cards.slice(from, to).map((game, i) => (
    <GameCard key={game.appid} data={cardFromCandidate(game, from + i + 1, t, devMode)} rank={from + i + 1}
              devMode={devMode} layout="row" writing={writing.includes(game.appid)}
              onAction={latest ? (action) => onCard(game, action) : undefined} />
  ));
  const user = turn.user;
  // a condition added, dropped, turned round or spoken for, a budget named, dropped or complained about, or the message
  // read as the answer
  const readSomething =
    user.include.length + user.exclude.length + user.anchors.length + (user.removed?.length ?? 0)
      + (user.kept?.length ?? 0) + (user.reversed?.length ?? 0) + (user.dropped_anchors?.length ?? 0) > 0
    || user.max_price != null || user.min_price != null || !!user.cleared_budget || !!user.kept_budget || !!user.answer;
  const reply = turn.reply;
  const fallback = !reply && !!user.fallback; // the server could not read the message: nothing changed
  // the reply leaves these to us: the words without a tag, and the tags that stand for one
  const weighed = turn.weighed ?? [];
  const unread = (user.unmatched ?? []).filter((word) => !weighed.includes(word));
  const covered = (turn.covered ?? []).filter((cover) => !user.kept?.some((item) => item.label === cover.word));
  const notes = user.fallback || !user.text ? [] : [
    ...covered.map((cover) => (cover.side === "include" ? d.coveredWanted : d.covered)(
      cover.word, cover.tags.map((tag) => tag.label))),
    ...(unread.length > 0 ? [d.unmatched(unread)] : []),
    ...(weighed.length > 0 ? [d.weighed(weighed, picks.length)] : []),
  ];
  const readNothing = !reply && !fallback && user.text && !readSomething && (user.unmatched?.length ?? 0) === 0;
  const introAvatar = !fallback && notes.length === 0 && !readNothing;

  return (
    <>
      {fallback && <ChatBubble role="assistant" avatar content={d.readFailed} />}
      {notes.map((note, i) => <ChatBubble key={note} role="assistant" avatar={i === 0} content={note} />)}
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
          <ChatBubble role="assistant" avatar={introAvatar}
                      content={(reply?.intro ?? d.listIntro(turn.candidates.length)) + partialNote} />
          {open ? (
            <div className={`${styles.cards} ${latest ? styles.newGames : ""}`}>
              <div className={styles.list}>
                {!games.some(meetsAll) && <p className={styles.partNote}>{d.noneMetAll}</p>}
                {picks.length > 0 && <h3 className={styles.part}>{d.picked(picks.length, pickedClose)}</h3>}
                {list(0, picks.length)}
                {headed && met.length > 0 && cards.length > picks.length
                  && <h3 className={styles.part}>{d.allMet(met.length)}</h3>}
                {list(picks.length, metEnd)}
                {partial > 0 && cards.length > metEnd && <h3 className={styles.partSome}>{d.someMet(partial)}</h3>}
                {list(metEnd, games.length)}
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

      {turn.question && !asking && (
        <div ref={questionRef} className={`${styles.questionAnchor} ${latest ? styles.newQuestion : ""}`}>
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
      {turn.question && !asking && turn.why && latest && (
        <div className={`${styles.indented} ${styles.newQuestion}`}>
          <QuestionWhy key={`${turn.turn}-${latest}`} question={turn.question} why={turn.why} initiallyOpen={false} />
        </div>
      )}
      {!turn.question && latest && turn.candidates.length > 0 && (
        <ChatBubble role="assistant" avatar content={d.noMoreQuestions} />
      )}
    </>
  );
}
