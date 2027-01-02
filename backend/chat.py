"""The chat: a language model for the conversation, our evidence checker for the truth.

1. understand(): what does the visitor want? "Is it bigger than the Moon?" becomes the full
   statement "The Earth is bigger than the Moon." For an open question ("How tall is ...?") the
   language model drafts an answer from memory, which is only a guess at this point.
2. The statement goes through the normal check (detector.analyze): only evidence decides.
3. explain(): the language model puts the evidence into plain words.

The language model's own memory never reaches the visitor as a fact: a drafted answer is shown only
if the evidence confirms it, and an explanation containing a number, a name or a verdict that is not
in the evidence is thrown away for the plain wording we already have.
"""
import re

import detector
import figures
import llm
import asking
import measures
import numbers_asked
import wikilocal
import reasons

MAX_MESSAGE = 8000
LONG_TEXT = 220          # a pasted post or paragraph is checked exactly as written
MANY_TEXT = 600          # longer texts are never split into questions
MAX_QUESTIONS = 3
TURNS = 4                # earlier messages the model sees
KINDS = ("claim", "question", "followup", "smalltalk")
URL = re.compile(r"\bhttps?://[^\s<>\"']+|\bwww\.[^\s<>\"']+", re.I)

HELLO = ("Hi! Tell me something you've heard, ask me a factual question, or paste a news link. "
         "I'll look for evidence and show you where the answer comes from.")
THANKS = "You're welcome! Send me anything else you'd like checked."
ABOUT = ("I'm Verify AI. I look for evidence in Wikipedia, news reports and fact-checks, and compare it with what "
         "you send me. If I can't find proof, I'll say so instead of guessing. I can't give opinions or predictions.")
MAKER = ("I was built by the Verify AI project team as a final-year student project at Brainware University. "
         "You can write to them from the Contact page.")
MODEL = ("I'm Verify AI, not ChatGPT or Gemini. A small open language model (Qwen3-4B) running on our own computer reads "
         "your message, and our evidence checker compares it with Wikipedia, news reports and fact-checks.")
NOT_A_FACT = ("I can only check facts, so I can't help with that one. Try a statement such as "
              "\u201cThe Eiffel Tower is in Paris\u201d, or paste a news link.")
NOT_YET = ("That hasn't happened yet, so there is no evidence to check. I can only check things that have already "
           "happened, for example \u201cIndia won the 2011 Cricket World Cup\u201d.")
OPINION = ("That depends on opinion, so evidence can't prove it right or wrong. Ask me about a fact instead, for example "
           "\u201cKolkata is the capital of West Bengal\u201d.")
NO_LAST = "I don't have an earlier result to explain yet. Send me something to check first."
NO_ANSWER = ("I couldn't work out an answer to check. If you've heard one, tell me and I'll look for evidence, "
             "for example \u201cCanberra is the capital of Australia.\u201d")
REPHRASE = "Please write that as a full statement, for example \u201cThe Earth orbits the Sun.\u201d"

_THANKS = re.compile(r"^\W*(?:ok(?:ay)?\W+)?(?:thanks?|thank\s+you|thx|great|nice|cool|got\s+it|ok(?:ay)?)\b[\w\s]{0,20}\W*$", re.I)
_HELLO = re.compile(r"^\W*(?:hi+|hey+|hello+|namaste|good\s+(?:morning|afternoon|evening))\b[\w\s]{0,20}\W*$", re.I)
# Questions about this site itself. They have no Wikipedia page, so they must never be searched as facts.
_ITSELF = r"(?:you(?!\s*-?\s*tube)|verify\s*ai|this\s+(?:ai|app|bot|chat|chatbot|site|website|tool))\b"
_ABOUT = re.compile(
    rf"\b(?:who|what)\s+(?:are|r)\s+(?:you|u)\b|\b(?:who|what)(?:\s+is|'s)\s+(?:verify\s*ai|this\s+(?:ai|app|bot|chatbot|site|website|tool))\b"
    rf"|\bhow\s+do(?:es)?\s+(?:{_ITSELF}|it)\s+work\b|\bwhat\s+(?:can|do)\s+you\s+do\b|\bwhat(?:\s+is|'s)\s+your\s+name\b"
    r"|\b(?:about|introduce)\s+yourself\b|\bare\s+you\s+(?:an?\s+)?(?:real\s+)?(?:ai|bot|robot|human|person|machine)\b", re.I)
_MAKER = re.compile(
    rf"\bwho\b.{{0,15}}\b(?:made|makes?|built|builds?|created?|creates|dev\w*lop\w*|designed?|trained?|owns?|runs?|(?:is|are)\s+behind)\s+{_ITSELF}"
    r"|\byour\s+(?:own\s+)?(?:creat[eo]rs?|makers?|dev\w*lopers?|owners?|founders?|team)\b"
    r"|\b(?:where\s+are\s+you\s+from|how\s+old\s+are\s+you|(?:when|where|how)\s+were\s+you\s+(?:born|made|built|created|trained))\b", re.I)
_MODEL = re.compile(
    r"\b(?:which|what)\s+(?:ai\s+|language\s+)?(?:model|llm|ai)\s+(?:are\s+you|do\s+you\s+use|is\s+behind\s+you)\b"
    r"|\bare\s+you\s+(?:using\s+|based\s+on\s+)?(?:chat\s*gpt|gpt|gemini|claude|qwen|llama|openai)\b", re.I)
_QUESTION = re.compile(
    r"\?\s*$|^\W*(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should|who|whom|whose|what|when|"
    r"where|which|why|how|\w+n['\u2019]t)\b", re.I)
_NO_APOSTROPHE = re.compile(r"\b(is|are|was|were|do|does|did|has|have|had|would|could|should)nt\b", re.I)
_PREDICTION = re.compile(r"^\W*(?:who|what|when|where|which|how)\b.{0,60}\b(?:will|going\s+to)\b|\bshould\s+i\b", re.I)
_WH = re.compile(r"^\W*(?:(?:in|on|at|from|to|by|for|of|with|during|under)\s+(?=wh))?(?:who|whom|whose|what|when|where|which|how)\b", re.I)
_PLAIN_FACT = re.compile(r"^\W*(?:who|what|when|where|which)\b(?!.*\b(?:you|your|yours|i|me|my|we|us|our|should|best|better|worst|favou?rite|love|weather|time\s+is\s+it)\b)"
                         r".*\b(?:is|are|was|were|does|do|did|causes?|means?)\s+\w", re.I)
_FOLLOWUP = re.compile(
    r"^\W*(?:but\s+|and\s+|so\s+)?(?:why|how\s+(?:do\s+you\s+know|come|sure)|are\s+you\s+sure|explain|tell\s+me\s+more|more|"
    r"(?:show\s+me\s+)?(?:the\s+)?(?:source|proof|evidence)s?|what\s+(?:is|are)\s+(?:the|your)\s+(?:source|proof|evidence)s?)"
    r"\b[\w\s]{0,30}\W*$", re.I)

_UNDERSTAND = """You prepare messages for a fact-checking engine. Reply with JSON only.
kind:
- "claim": the user states something, or asks whether something is true (yes/no question).
- "question": the user asks for a fact (who, what, when, where, how many).
- "followup": the user asks about the previous result (why, explain, source).
- "smalltalk": greetings, opinions, advice, predictions, jokes, requests to write something.
statement:
- claim: the user's claim as ONE full sentence. Keep the user's meaning exactly, even if it is false. Never correct it. Replace words like it, he, she, they with the name from the conversation. Turn a yes/no question into a statement.
- otherwise: "".
Examples:
"Is the Earth larger than the Sun?" -> {"kind":"claim","statement":"The Earth is larger than the Sun."}
"einstein invented the telephone right?" -> {"kind":"claim","statement":"Albert Einstein invented the telephone."}
"Isn't the moon made of cheese" -> {"kind":"claim","statement":"The Moon is made of cheese."}
Conversation about the Taj Mahal, then "was it built in 1700?" -> {"kind":"claim","statement":"The Taj Mahal was built in 1700."}
"When did India become independent?" -> {"kind":"question","statement":""}
"Which phone should I buy?" -> {"kind":"smalltalk","statement":""}"""
_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["kind", "statement"], "properties": {
    "kind": {"type": "string", "enum": list(KINDS)}, "statement": {"type": "string", "maxLength": 300}}}

_ANSWER = """Answer the question with ONE short full sentence that names its subject, for example:
"When did India become independent?" -> India became independent in 1947.
If the question says it, he, she or they, use the name from the conversation. If you don't know, reply only: UNKNOWN"""

_GUESS = """Give the single most likely answer to the question as ONE short full sentence that uses the question's own words and
names the answer, for example: "Which city is called the Pink City?" -> Jaipur is called the Pink City.
Your answer is checked against sources before anyone sees it, so always give one, even if you are not sure."""

_FULL = """The user's new message continues the conversation. Write what they now ask as ONE full question that can be understood
without the conversation. Only use words from the conversation and the message. Examples:
Conversation about how tall Mount Everest is, then "what about K2?" -> How tall is K2?
Conversation about who wrote Hamlet, then "and Macbeth?" -> Who wrote Macbeth?
Reply with the question only. If it does not continue the conversation, reply only: UNKNOWN"""

_READ = """Answer the question using ONLY the passages. Reply with ONE short full sentence that names its subject and
keeps numbers, dates and units exactly as written, for example:
"When did India become independent?" -> India became independent on 15 August 1947.
"Which country hosted the 1900 Olympics?", when a passage says they were held in Paris, France -> France hosted the 1900 Olympics.
If the question says first, second or only, the passage must say so too, about the same thing.
Never use your own memory. If the passages don't say it, reply only: UNKNOWN"""

_EXPLAIN = """You explain the result of a fact-check to an ordinary person in simple English.
Write 2 or 3 short sentences. Use ONLY the evidence given. Never add facts, numbers or names from your own memory.
The result is already decided: never change it or doubt it. Say which source shows it. No lists, no links, no headings."""

_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][a-z]+)?", re.U)
_POINTS_BACK = re.compile(r"\b(?:it|its|he|she|they|him|her|his|their|them|there)\b", re.I)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_ORDINARY = {word.casefold() for word in (
    "a an the this that these those it he she they we you i in on at by for from to of and but or so if as is are was "
    "were be been has have had not no yes there here however according also because since while although both only "
    "wikipedia wikidata google news source sources evidence claim statement result fact facts true false").split()}


def _numbers(text):
    return {number.replace(",", "").rstrip(".") for number in _NUMBER.findall(text or "")}


def _names(text):
    """Capitalised words that are not just the start of a sentence."""
    names = set()
    for match in _WORD.finditer(text or ""):
        word = match.group().split("'")[0].split("\u2019")[0]
        if word[:1].isupper() and word.casefold() not in _ORDINARY:
            before = text[:match.start()].rstrip(" \"'\u201c\u2018(")
            if before and before[-1] not in ".!?:\n":
                names.add(word.casefold())
    return names


def _words(text):
    return {word.casefold().split("'")[0].split("\u2019")[0] for word in _WORD.findall(text or "")}


# Words around a claim that are not part of it: "I heard on WhatsApp that ... is it real?"
_CHATTY = {detector._stem(word) for word in (
    "please check verify tell say said says heard hear read saw seen think thought know wonder wondering someone somebody "
    "friend people everyone whatsapp facebook instagram twitter youtube post message forwarded really actually right "
    "correct real fake true false truth just hey hi hello can could you me my do does did isn aren wasn weren doesn didn "
    "don hasn haven am im ive claim fact statement about ok okay well now what whether would like").split()}
_NOT = re.compile(r"\b(?:not|no|never|none|nobody|cannot|\w+n['\u2019]t)\b", re.I)
_TAG = re.compile(r"^\W*\w+n['\u2019]?t\b|,?\s*\b\w+n['\u2019]?t\s+(?:it|he|she|they|that|we|you)\s*\?*\s*$", re.I)  # "Isn't ...", "..., isn't it?"


def _in_order(statement, message):
    """Do the words both share come in the same order? "Is the Earth larger than the Sun?" must not
    become "The Sun is larger than the Earth"."""
    order = lambda text: list(dict.fromkeys(
        detector._stem(word.casefold()) for word in _WORD.findall(text) if word.casefold() not in _ORDINARY))
    ours, theirs = order(statement), order(message)
    return [word for word in ours if word in theirs] == [word for word in theirs if word in ours]


def _keeps_the_claim(statement, message, before=""):
    """Did the rewritten claim keep the visitor's own words, numbers and "not"? A model that "corrects" a
    false claim would make us check something the visitor never said. before: the earlier messages, whose
    names may replace "it" or "he"."""
    ordinary = {detector._stem(word) for word in _ORDINARY}
    stems = lambda text: {detector._stem(word) for word in _words(text)} - ordinary
    used, said = stems(statement), stems(message) - _CHATTY
    if not used or _numbers(statement) - _numbers(message + " " + before) or _numbers(message) - _numbers(statement):
        return False
    if bool(_NOT.search(statement)) != bool(_NOT.search(_TAG.sub(" ", message))):
        return False
    limits = lambda text: set(re.findall(detector._QUALIFIERS, text.casefold()))
    if limits(statement) != limits(message):
        return False
    # Nothing the visitor said may go missing, and at most a first name may be added
    # ("einstein" -> "Albert Einstein"): "in Rome" must not turn into "in Paris".
    missing, added = said - used, used - said - stems(before)
    if len(missing) == len(added) == 1 and re.search(r"\b(?:did|does|do)\b", message, re.I):
        # "Did India win ...?" -> "India won ...": the same verb, never a name.
        (old,), (new,) = missing, added
        written = [word for word in _WORD.findall(statement) if detector._stem(word.casefold()) == new]
        if old[:1] == new[:1] and written and written[0].islower():
            return True
    return not missing and len(added) <= 1


_ENDING = re.compile(r"\s*,?\s*\b(?:right|correct|true|yes|no|ok(?:ay)?|huh|eh|is\s+(?:it|that|this)\s+(?:true|right|correct|real)|"
                     r"(?:is|are|was|were|do|does|did|has|have|had|can|will|would)n['\u2019]?t\s+(?:it|he|she|they|that|we|you))\s*\?+\s*$", re.I)
_OPENING = re.compile(r"^\W*(?:(?:so|well|and|but|hey|hi|ok(?:ay)?|then|now)\b[\s,]+)+(?=\w)", re.I)
_STARTS_AS_QUESTION = re.compile(
    r"^\W*(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should|isn['\u2019]?t|aren['\u2019]?t|wasn['\u2019]?t|didn['\u2019]?t|"
    r"doesn['\u2019]?t|who|whom|whose|what|when|where|which|why|how)\b", re.I)


def _tidy(statement):
    """"So the Earth orbits the Moon, right?" -> "The Earth orbits the Moon." A leftover "right?" hides the claim
    from the evidence check."""
    text = _OPENING.sub("", statement.strip())
    cut = _ENDING.sub("", text)
    if cut != text:
        text = cut.rstrip(" ,.") + "."
    return text[:1].upper() + text[1:]


def _with_names(statement, message):
    """"Leonardo da Vinci painted the mona lisa." -> "... the Mona Lisa." for a message typed without capitals, so
    the painting's own article is found. Only phrases Wikipedia itself writes as a name: not "capital city"."""
    local = wikilocal.get()
    if not local or message != message.lower():
        return statement
    words = re.split(r"(\W+)", statement)        # words at even places, what stands between them at odd ones
    count, start = (len(words) + 1) // 2, 0
    plain = lambda word: not word.islower() or word in _ORDINARY or word in detector._QUERY_STOPWORDS
    while start < count:
        for size in range(min(5, count - start), 1, -1):
            first, last = 2 * start, 2 * (start + size - 1)
            phrase = "".join(words[first:last + 1])
            if plain(words[first]) or plain(words[last]) or not re.fullmatch(r"[a-z'’ -]+", phrase):
                continue
            title = local.title_of(phrase)
            if title.casefold() == phrase and title.split()[-1][:1].isupper():
                words[first:last + 1] = [title] + [""] * (last - first)
                start += size - 1
                break
        start += 1
    return "".join(words)


def _history(turns):
    return [{"role": "assistant" if turn["role"] == "assistant" else "user", "content": turn["text"][:300]}
            for turn in turns[-TURNS:] if turn["text"].strip()]


_CONTINUES = re.compile(r"^\W*(?:(?:so|and|but|ok(?:ay)?|then)\W+)*(?:(?:what|how)\s+about\b|(?:and|for|in|as\s+per|according\s+to)\s+\S)", re.I)


def _full_question(message, turns, before):
    """"what about K2?" after "How tall is Mount Everest?" -> "How tall is K2?", or "". Every word must come from the
    conversation, and everything the visitor named must still be there."""
    if not before or len(message.split()) > 12 or not _CONTINUES.match(message) or not _QUESTION.search(message):
        return ""
    try:
        full = llm.ask([{"role": "system", "content": _FULL}, {
            "role": "user", "content": f"Conversation so far:\n{before}\n\nNew message: {message}"}], max_tokens=50)
    except llm.Unavailable:
        return ""
    full = full.strip().strip('"').split("\n")[0].strip()
    if not _WH.match(full) or _CONTINUES.match(full) or "UNKNOWN" in full:
        return ""
    ordinary = {detector._stem(word) for word in _ORDINARY}
    stems = lambda text: {detector._stem(word) for word in _words(text)} - ordinary
    heard = " ".join([message, *(turn["text"] for turn in turns[-TURNS:])])
    own = stems(re.sub(_CONTINUES.pattern.replace(r"\s+\S", ""), "", message, flags=re.I)) - _CHATTY
    if stems(full) - stems(heard) - {"mani", "much", "tall", "long"} or own - stems(full) or _numbers(message) - _numbers(full):
        return ""
    return full


def about_itself(message):
    """The reply to "who built you?" and the like, or ""."""
    if len(message) >= 60:
        return ""
    for asked, reply in ((_MODEL, MODEL), (_MAKER, MAKER), (_ABOUT, ABOUT)):
        if asked.search(message):
            return reply
    return ""


def without_opening(message):
    """"so what is ...?" asks the same as "what is ...?"."""
    bare = _OPENING.sub("", message)
    return bare if _STARTS_AS_QUESTION.match(bare) else message


def questions_in(message):
    """The separate questions of one message ("what is the population of india ? where does it stand in asia ?"), or []."""
    parts = [part.strip() for part in re.split(r"(?<=\?)\s+|\s*\n\s*", message) if re.search(r"\w", part)]
    if len(parts) < 2 or len(message) > MANY_TEXT or URL.search(message):
        return []
    asks = lambda part: len(part.split()) >= 3 and _STARTS_AS_QUESTION.match(_OPENING.sub("", part))
    return parts[:MAX_QUESTIONS] if all(asks(part) for part in parts) else []


def _several_statements(message):
    """"Mars has two moons. Jupiter is the largest planet.": checked as written, with nothing to work out first."""
    first = re.split(r"(?<=[.!?])\s+", message)[0]
    return ("?" not in message and not _QUESTION.search(message) and not _POINTS_BACK.search(first)
            and len(detector.extract_claims(message)) >= 2)


def understand(message, turns=(), has_result=False):
    """{"kind": "link" | "claim" | "question" | "followup" | "say", "statement": str, "reply": str}, or
    {"kind": "several", "parts": [str]} for a message with more than one question: each is then sent by itself."""
    say = lambda text: {"kind": "say", "statement": "", "reply": text}
    message = re.sub(r"[ \t]+", " ", message).strip()
    message = _NO_APOSTROPHE.sub(r"\1n't", message)
    parts = questions_in(message)
    replies = [about_itself(part) for part in parts]
    if parts and all(replies):
        return say(" ".join(dict.fromkeys(replies)))        # "who built you? do you know your creator?": one reply
    if parts:
        return {"kind": "several", "statement": "", "reply": "", "parts": parts}
    link = URL.search(message)
    # A long post that mentions a link is checked as the post it is.
    if link and len(message) - len(link.group()) < LONG_TEXT:
        return {"kind": "link", "statement": link.group().rstrip(".,;:!?)"), "reply": ""}
    if _HELLO.match(message):
        return say(HELLO)
    if _THANKS.match(message):
        return say(THANKS)
    if reply := about_itself(message):
        return say(reply)
    if _FOLLOWUP.match(message):
        return {"kind": "followup", "statement": "", "reply": ""} if has_result else say(NO_LAST)
    if len(message) >= LONG_TEXT or _several_statements(message):
        return {"kind": "claim", "statement": message, "reply": ""}
    if _PREDICTION.search(message):
        return say(NOT_YET if reasons.future(message) else NOT_A_FACT)
    message = without_opening(message)
    said = [turn["text"] for turn in turns]
    about = figures.with_country(message, said) if _POINTS_BACK.search(message) else message
    about = figures.continued(message, said) or about
    if figures.asked(about):
        return {"kind": "question", "statement": about, "reply": "", "question": about}    # answered from the records, not from memory
    if first := figures.rank_asked(message, said) if _WH.match(message) else "":
        return {"kind": "question", "statement": first, "reply": ""}
    message = measures.continued(message, [turn["text"] for turn in turns if turn["role"] != "assistant"]) or message       # "in feet ?"
    if size := measures.asked(message):
        message = measures.question(size)       # "i mean Eiffel tower height in feet ?"
        if detector.size_of(message):           # the article and the record say it: nothing to remember
            return {"kind": "question", "statement": message, "reply": "", "question": message}
    before = "\n".join(f"{turn['role']}: {turn['content']}" for turn in _history(turns))
    if full := _full_question(message, turns, before):
        return {**understand(full, turns, has_result), "question": full}
    asks = bool(_QUESTION.search(message))
    try:
        # The conversation is quoted inside one message, so it reads as data and not as instructions.
        out = llm.ask([{"role": "system", "content": _UNDERSTAND},
                       {"role": "user", "content": f"Conversation so far:\n{before or '(none)'}\n\nNew message:\n{message}"}],
                      _SCHEMA, max_tokens=120)
        kind, statement = out["kind"], _tidy(out["statement"])
    except (llm.Unavailable, KeyError, AttributeError, TypeError):
        return say(REPHRASE) if asks and _tidy(message).endswith("?") else {
            "kind": "claim", "statement": _tidy(message), "reply": ""}
    if kind not in ("claim", "question", "followup") and _PLAIN_FACT.match(message):
        kind = "question"       # the model takes "What is gravity?" for small talk
    if kind in ("claim", "question"):
        # "Is ...?" asks about the visitor's own claim; "Who ...?" asks for a fact.
        kind = "question" if _WH.match(message) or re.match(r"^\W*[\w-]+\s+of\s+(?:which|what)\b.*\?", message, re.I) else "claim"
    if kind == "claim":
        earlier = " ".join(turn["text"] for turn in turns[-TURNS:])
        if not (_keeps_the_claim(statement, message, earlier) and _in_order(statement, message)):
            statement = _tidy(message)      # "so the Earth is flat, right?" is a statement without its ending
            if statement.endswith("?") or (asks and _STARTS_AS_QUESTION.match(statement)):
                return say(REPHRASE)
        return {"kind": "claim", "statement": _with_names(statement, message), "reply": ""}
    if kind == "question":
        # The evidence is searched with the question's own words (main.answer_question), so the model isn't asked what it
        # remembers, unless "it" has to be filled in from the conversation or several numbers have to be told apart.
        if not _POINTS_BACK.search(message) and not numbers_asked.parse(message):
            return {"kind": "question", "statement": message, "reply": "", **({"question": message} if size else {})}
        return {**(_draft_answer(message, before) or (
            say(NO_ANSWER) if _POINTS_BACK.search(message) else {"kind": "question", "statement": message, "reply": ""})),
                **({"question": message} if size else {})}
    if kind == "followup":
        return {"kind": "followup", "statement": "", "reply": ""} if has_result else say(NO_LAST)
    return say(OPINION if reasons.opinion(message) else NOT_A_FACT)


def _draft_answer(question, before):
    """The model's own answer, from memory: only something to check, never shown before it is confirmed."""
    answer = ""
    for prompt in (_ANSWER,) if _POINTS_BACK.search(question) else (_ANSWER, _GUESS):     # it says UNKNOWN too easily
        try:
            said = llm.ask([{"role": "system", "content": prompt}, {
                "role": "user", "content": f"Conversation so far:\n{before or '(none)'}\n\nQuestion: {question}"}], max_tokens=60)
        except llm.Unavailable:
            return None
        if answer := _with_names(_full_answer(question, said.strip().strip('"').split("\n")[0]), question):
            break
    return {"kind": "question", "statement": answer, "reply": ""} if answer else None


def remembered(question):
    """What the language model remembers, or "": a hint where to look, never an answer."""
    return (_draft_answer(question, "") or {}).get("statement", "")


def read_answer(question, passages, about="", most=5):
    """An answer the model reads in the evidence, or "". Still only something to check: numbers and names
    that are not in the passages are refused here, and the evidence check then decides."""
    text = "\n".join(f"- {source}: {snippet[:700]}" for source, snippet in passages[:most])
    if not text:
        return ""
    about = f"\n(The question is about: {about})" if about and _POINTS_BACK.search(question) else ""
    try:
        answer = llm.ask([{"role": "system", "content": _READ},
                          {"role": "user", "content": f"Passages:\n{text}\n\nQuestion: {question}{about}"}], max_tokens=70)
    except llm.Unavailable:
        return ""
    answer = _with_names(_full_answer(question, answer.strip().strip('"').split("\n")[0]), question)
    known = text + " " + question + " " + about
    return "" if _numbers(answer) - _numbers(known) or _names(answer) - _words(known) else answer


_MEASURES = {
    "tall": r"tall|high|height", "high": r"high|tall|height|elevation|altitude", "deep": r"deep|depth", "long": r"long|length|lasted|years?|days?|hours?|minutes?",
    "wide": r"wide|width|breadth", "far": r"far|distance|away|from", "heavy": r"heavy|weigh\w*|weight|mass", "old": r"old|age|aged|years?|born|built",
}


def _full_answer(question, answer):
    """The drafted answer as a statement that can be checked, or "". A bare "William Shakespeare." says
    nothing: any page about him would "confirm" it, so it becomes "William Shakespeare wrote Hamlet."."""
    answer = re.sub(r"[*_`]+", "", answer).strip()
    answer = re.sub(r"^.*\?\W*(?:->|\u2192)\s*", "", answer)      # the question copied in front of its answer
    if "UNKNOWN" in answer.upper() or answer.endswith("?") or not answer:
        return ""
    how = re.match(r"\W*how\s+(\w+)", question, re.I)
    if how and how.group(1).casefold() in _MEASURES:
        # "How deep ...?" is not answered by "2550 km in length".
        named = {asked for asked, words in _MEASURES.items() if re.search(rf"\b(?:{words})\b", answer, re.I)}
        if named and how.group(1).casefold() not in named:
            return ""
    ordinary = {detector._stem(word) for word in _ORDINARY}
    asked = {detector._stem(word) for word in _words(_WH.sub("", question))} - ordinary - _CHATTY
    if asked & {detector._stem(word) for word in _words(answer)}:
        return answer
    thing = re.match(r"^\W*(?:who|what|which)\s+(is|are|was|were)\s+(the\s+.+?)\W*$", question, re.I)
    if thing and len(answer.split()) <= 6:      # "who is the author of Hamlet?" -> "The author of Hamlet is ..."
        return f"{thing.group(2)[:1].upper()}{thing.group(2)[1:]} {thing.group(1).lower()} {answer.rstrip('.')}."
    # "where was modi born?" -> "Modi was born in Vadnagar."
    place = re.match(r"^\W*(where|when)\s+(is|are|was|were)\s+(.+?)(?:\s+(born|built|founded|established|held|launched|opened|"
                     r"completed|located|situated|buried|killed|assassinated|invented|discovered|published|released))?\W*$", question, re.I)
    if place and len(answer.split()) <= 12 and (place.group(4) or place.group(1).casefold() == "where"):
        joined = "" if re.match(r"(?:in|on|at|near|off|between|around|during)\b", answer, re.I) else (
            "on " if re.match(r"\d{1,2}\s+[A-Z]|[A-Z][a-z]+\s+\d{1,2}\b", answer) else "in ")
        answer = answer[:1].lower() + answer[1:] if not joined else answer
        verb = f"{place.group(4).lower()} " if place.group(4) else ""
        return f"{place.group(3)[:1].upper()}{place.group(3)[1:]} {place.group(2).lower()} {verb}{joined}{answer.rstrip('.')}."
    if len(answer.split()) <= 6 and (said := asking.in_full(question, answer.rstrip("."))):
        return said
    verb = re.match(r"^\W*who\s+(?!(?:is|are|was|were|do|does|did|has|have|had)\b)(\w+\s+.+?)\W*$", question, re.I)
    return f"{answer.rstrip('.')} {verb.group(1)}." if verb and len(answer.split()) <= 6 else ""


def _quotes(result, tone=""):
    """[(source, text)] behind the answer, the deciding quote first."""
    found = []
    for claim in result.get("claims") or []:
        told = claim.get("explanation") or {}
        if told.get("quote"):
            found.append((told.get("source") or "Source", told["quote"]))
        for item in claim.get("evidence") or []:
            if item.get("stance") == claim.get("label") and item.get("snippet"):
                found.append((item["source"], item["snippet"][:350]))
    for item in result.get("fact_checks") or []:
        # An old "India has not surpassed China" (2022) does not explain why today's answer is confirmed.
        if item.get("title") and item.get("verdict") not in ("unclear", {"real": "false", "fake": "true"}.get(tone)):
            found.append((item.get("name") or "Fact-check", item["title"]))
    seen, unique = set(), []
    for source, text in found:
        if text[:80] not in seen:
            seen.add(text[:80])
            unique.append((source, text))
    return unique[:4]


_SAYS_TRUE = re.compile(r"\b(?:is|are|was|were)\s+(?:\w+\s+)?(?:true|correct|accurate|right|confirmed|real)\b", re.I)
_SAYS_FALSE = re.compile(r"\b(?:is|are|was|were)\s+(?:\w+\s+)?(?:false|incorrect|wrong|untrue|fake|inaccurate)\b|"
                         r"\b(?:not|n't)\s+(?:true|correct|accurate|right|real)\b", re.I)


def _grounded(text, allowed, tone):
    """Only numbers and names from the evidence, and no verdict other than ours."""
    if _numbers(text) - _numbers(allowed) or _names(text) - _words(allowed) or URL.search(text):
        return False
    says_false = bool(_SAYS_FALSE.search(text))
    says_true = bool(_SAYS_TRUE.search(_SAYS_FALSE.sub(" ", text)))
    return not (tone == "real" and says_false or tone == "fake" and says_true
                or tone not in ("real", "fake") and (says_true or says_false))


def _credits_right(text, quotes):
    """Is every number in the source it is credited to? With two sources that give 1.47 and 1.464 billion, the model
    could easily swap them."""
    credited = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\"\u201c])", text):
        named = [quote for source, quote in quotes if _named_in(source, sentence)]
        credited = named or credited        # "Wikipedia says ... It adds that ...": still the same source
        if credited and _numbers(sentence) - _numbers(" ".join(credited)):
            return False
    return True


def _named_in(source, sentence):
    """Does the sentence name this source? "Wikipedia" alone means any of its pages, "Wikipedia (India)" that one."""
    said, (site, _, page) = sentence.casefold(), re.sub(r"^News:\s*", "", source).casefold().replace("(", ":").replace(")", "").partition(":")
    site, page = site.strip(), page.strip()
    if not site or site not in said:
        return False
    told = re.findall(re.escape(site) + r"\s*[:(]\s*([^):\n]+)", said)
    return not told or not page or any(page in one or one.strip() in page for one in told)


def plain_words(result):
    """The explanation without a language model."""
    summary = (result.get("plain") or {}).get("summary") or ""
    reasons = [(claim.get("explanation") or {}).get("why") for claim in result.get("claims") or []]
    text = summary or next((reason for reason in reasons if reason), "")
    return text or "We couldn't find a trusted source that confirms or denies this."


def explain(result, answer, tone, question=""):
    """(text, written by the language model?) for a finished check."""
    text, written = _explained(result, answer, tone, question)
    return (f"{result['note']} {text}", written) if result.get("note") and not question else (text, written)


def _explained(result, answer, tone, question):
    worked_out = next((claim["explanation"]["why"] for claim in result.get("claims") or []
                       if (claim.get("explanation") or {}).get("worked_out")), "")
    if worked_out:
        return worked_out, False      # a sum is shown as it was done
    if result.get("said") and not question:
        return result["said"], False      # the sentence with the number is shown below: nothing to put into other words
    quotes, plain = _quotes(result, tone), plain_words(result)
    if not quotes or tone not in ("real", "fake", "mixed"):
        return plain, False      # nothing found: there is nothing to explain, only a chance to invent
    claims = " ".join(claim.get("claim", "") for claim in result.get("claims") or [])[:600]
    evidence = "\n".join(f"- {source}: \"{text}\"" for source, text in quotes)
    if result.get("reply"):     # the answer to a question is shown above this text
        about = (f"Question: {result.get('question', '')}\nAnswer, already shown to the user: {result['reply']}\n"
                 "Result: the evidence confirms this answer. Don't repeat the answer and don't call it a claim: say what the sources say.")
    else:
        about = f"Claim: {claims}\nResult: {answer}"
    facts = f"{about}\nEvidence:\n{evidence}"
    asked = f"\n\nThe user now asks: {question[:300]}" if question else ""
    try:
        text = llm.ask([{"role": "system", "content": _EXPLAIN}, {"role": "user", "content": facts + asked}], max_tokens=160)
    except llm.Unavailable:
        return plain, False
    text = re.sub(r"[*_#`]+", "", text).strip()
    if not _grounded(text, facts, tone) or not question and not _credits_right(text, quotes):
        return plain, False
    return text, True
