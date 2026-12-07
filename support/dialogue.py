"""Small conversational turns that can be answered without store actions."""
import re


THANKS_REPLY = "You're welcome!"
GOODBYE_REPLY = "Bye! Take care."
ACK_REPLY = "Got it."
WAITING_REPLY = "Sure. Send the order ID whenever you're ready."
TICKET_ACK = "Of course. Your support reference is "
TICKET_REPLY = "Your most recent support ticket in this chat is "
NO_TICKET = "You don't have a support ticket in this chat yet."

# Match the whole message, so "okay, but my order is late" can still request help.
PHRASE = re.compile(
    r"\b(?:(?P<goodbye>byee*(?: bye)?|goodbye|good night|see you(?: later)?|take care|alvida)"
    r"|(?P<thanks>thank(?:s| ?you)(?: (?:so much|a lot|very much))?(?: for (?:your|the) help)?|"
    r"thx|ty|shukriya|dhanyavaad)"
    r"|(?P<acknowledge>ok(?:ay)?|okey|got it|understood|all right|alright|sounds good|"
    r"theek(?: hai)?|thik(?: hai)?|accha|achha|cool))\b"
)


def social_act(text: str) -> str | None:
    words = re.sub(r"[\s.,!?…]+", " ", text.casefold().replace("👍", " okay ")).strip()
    matches = list(PHRASE.finditer(words))
    if not matches:
        return None
    remaining = PHRASE.sub(" ", words).split()
    if any(word not in {"and", "ji", "yaar", "yar", "bhai"} for word in remaining):
        return None
    acts = {match.lastgroup for match in matches}
    return next(act for act in ("goodbye", "thanks", "acknowledge") if act in acts)


def task_history(messages: list[dict]) -> list[dict]:
    """Keep the current task across pleasantries. A farewell ends that task."""
    history = []
    is_aside = False
    for message in messages[:-1]:
        content = message["content"]
        if message["role"] == "user":
            act = social_act(content)
            is_aside = act is not None
            if act == "goodbye":
                history.clear()
        elif content == GOODBYE_REPLY:
            history.clear()
            continue
        elif not is_aside and history and history[-1]["role"] == "user" and (
                content in (THANKS_REPLY, ACK_REPLY, WAITING_REPLY, NO_TICKET)
                or content.startswith((TICKET_ACK, TICKET_REPLY))):
            # The model can also recognize a courtesy phrased outside the common expressions above.
            history.pop()
            continue
        if not is_aside:
            history.append(message)
    return [*history, messages[-1]]
