"""Writes decision questions for Laya, with their answers, as token ids.

For step 2 of milestone 24 (`docs/TEXT_ENCODERS.md`): the int8 model is
measured against the real one on these. Each question is made from pools of
sentences whose answer is known by construction, of kinds Laya's card lists:
routing a support ticket, its urgency, whether the writer is angry, a
review's rating, whether it reports a delivery problem, checking a statement
against a passage, and the emotion of a message. They are easy on purpose:
the measurement is of what int8 loses, and a question the real model gets
wrong says nothing about that.

Each is put together as Laya's `build_sequence` does,

    [CLS] <type> question: ... [SEP] [MASK] option 0 [MASK] option 1 ... [SEP] state [SEP]

and made exactly `--tokens` long: the state is cut, or, if it is short,
neutral sentences that do not change the answer are added before the cut.
That is the one length a commitment has. With `--natural` nothing is added:
a question keeps its own length, cut at `--tokens`, and is padded to it with
the padding token, for a padded model (`docs/PADDING.md`). The same seed gives
the same questions either way.

Run in an environment with Hugging Face `tokenizers`, which the package does
not depend on, with Laya's `tokenizer.json`:

    python tools/laya_questions.py TOKENIZER_JSON OUT.npz [--tokens 128] [--seed 24]

`OUT.npz` holds `ids` (n, tokens) int32, `markers` (n, 6) int32 with -1 for
none, `question_type` (n,), `answer` (n,), `family` (n,), `text` (n,) the
questions as JSON, `length` (n,) each question's own length and `pad` the
padding token. Nothing is downloaded.
"""

from __future__ import annotations

import argparse
import json
import random

QUESTION_TYPES = ("choice", "score", "noul")

TEAMS = {
    "billing": "charges, refunds, invoices and payment",
    "technical": "errors, crashes and things that do not work",
    "shipping": "deliveries, parcels and tracking",
    "account": "logging in, passwords and profile details",
}
ISSUES = {
    "billing": [
        "I was charged twice for the same order this month.",
        "My invoice shows a fee I never agreed to.",
        "I asked for a refund three weeks ago and the money has not come back.",
        "My card was billed after I had already cancelled the plan.",
        "The amount taken from my account is higher than the price on your site.",
    ],
    "technical": [
        "The app crashes every time I open the settings page.",
        "When I click save, the page shows an error and nothing is saved.",
        "The export button does nothing at all since the last update.",
        "The dashboard stays blank and keeps loading forever.",
        "Uploading a file fails with an error code halfway through.",
    ],
    "shipping": [
        "My parcel has not arrived and the tracking has not changed for a week.",
        "The courier marked my package as delivered, but it is not here.",
        "The box arrived at the wrong address, two streets away.",
        "My delivery was due on Monday and there is still no sign of it.",
        "The tracking number you sent me does not work on the courier's site.",
    ],
    "account": [
        "I cannot log in: it says my password is wrong, and the reset email never comes.",
        "I need to change the email address on my profile and cannot find where.",
        "My account was locked after I typed the wrong password once.",
        "I want to update my name on the account, but the field cannot be edited.",
        "Two-factor codes are sent to an old phone number I no longer have.",
    ],
}
TONES = {
    "angry": [
        "This is absolutely unacceptable and I am furious.",
        "I am fed up with your useless service and I am very angry.",
        "Frankly I am livid; this is the worst support I have ever dealt with.",
    ],
    "calm": [
        "No rush, and thank you for your help.",
        "I am sure it is a small mix-up; thanks in advance.",
        "I appreciate your help whenever you have a moment.",
    ],
}
URGENCY = [
    "This is not urgent at all; any time in the next month is fine.",
    "It would be nice to have this sorted out this week.",
    "I need this resolved by tomorrow at the latest.",
    "This is an emergency: my business is stopped until it is fixed, please help right now.",
]
URGENCY_LEVELS = [
    "not urgent, can wait weeks",
    "somewhat urgent, within days",
    "urgent, within a day",
    "critical, needs action immediately",
]
TICKET_FILLER = [
    "My customer number is 58213.",
    "I have been a customer for about three years.",
    "I am writing from my work address.",
    "I use the service on both my laptop and my phone.",
    "My order number is 7731-B.",
    "I live in a small town outside the city.",
    "I first noticed this on Tuesday morning.",
    "A colleague of mine uses the same plan.",
    "I already read the help pages before writing.",
    "You can reach me at this address during office hours.",
]
NAMES = ["Alex", "Sam", "Jordan", "Robin", "Taylor", "Chris", "Morgan", "Jamie"]

REVIEWS = {
    1: [
        "It broke on the first day and the company ignored my messages.",
        "Complete waste of money; it does not work at all.",
    ],
    2: [
        "It works, but badly, and it feels cheap.",
        "Disappointing: half of the features do not do what the box says.",
    ],
    3: [
        "It is fine. Nothing special, nothing terrible.",
        "Average quality for the price; it does the job most of the time.",
    ],
    4: [
        "Very good overall, with only a couple of small annoyances.",
        "I like it a lot and would buy it again, though setup was fiddly.",
    ],
    5: [
        "Absolutely perfect. Best purchase I have made all year.",
        "Outstanding quality; it exceeded every expectation I had.",
    ],
}
PRODUCTS = ["blender", "desk lamp", "kettle", "backpack", "pair of headphones", "office chair"]
DELIVERY_PROBLEMS = [
    "It arrived two weeks late and the box was crushed.",
    "The courier left it in the rain and the parcel was soaked.",
]
DELIVERY_FINE = [
    "It arrived on time and well packed.",
    "Delivery was quick and the parcel was in perfect condition.",
]
REVIEW_FILLER = [
    "I bought it for my kitchen.",
    "I have used it every day for a month.",
    "My sister has the older model.",
    "I compared a few brands before choosing this one.",
    "The colour is a dark grey.",
    "It came with a short manual in several languages.",
    "I paid for it with a gift card.",
    "It is a little heavier than I expected.",
    "I ordered it on a Thursday evening.",
    "The model number is printed on the bottom.",
    "I keep it on the shelf by the window.",
    "My flat is fairly small.",
]

PEOPLE = ["Maria", "Kenji", "Amara", "Lukas", "Priya", "Tomás", "Ingrid", "Omar"]
CITIES = ["Lisbon", "Osaka", "Nairobi", "Hamburg", "Pune", "Valencia", "Oslo", "Cairo"]
JOBS = ["nurse", "carpenter", "teacher", "pilot", "chemist", "baker", "architect", "lawyer"]
PETS = ["a cat", "two dogs", "a parrot", "no pets", "a rabbit", "three fish"]
FACT_FILLER = [
    "The weather that year was unusually mild.",
    "The neighbourhood has a market every Saturday.",
    "Public transport in the area is good.",
    "Many people there cycle to work.",
    "The local library was renovated recently.",
    "Prices in the shops there have gone up.",
    "There is a river through the middle of town.",
    "The schools close for two weeks in spring.",
    "A new bridge opened there last year.",
    "Most shops close early on Sundays.",
]

EMOTIONS = {
    "joy": [
        "I just found out I got the job, I cannot stop smiling!",
        "We finally moved into our new home and everything feels wonderful.",
    ],
    "sadness": [
        "My old dog died this morning and the house feels empty.",
        "I miss my friends so much since they moved away; I cried all evening.",
    ],
    "anger": [
        "They cancelled my flight without telling me and I am furious.",
        "Someone keyed my car in the car park and I am so angry I could scream.",
    ],
    "fear": [
        "I heard someone trying the handle of my front door at night and I am terrified.",
        "The test results come tomorrow and I am scared it is bad news.",
    ],
}
EMOTION_FILLER = [
    "I am writing this on my phone.",
    "It is Sunday evening here.",
    "I had soup for dinner.",
    "The street outside is quiet.",
    "My laptop battery is almost flat.",
    "I work in an office near the station.",
    "The heating in my building is on.",
    "I have a meeting at nine tomorrow.",
    "My brother lives in another country.",
    "I usually go for a walk after lunch.",
    "There is a pile of laundry on the chair.",
    "The kettle has just boiled.",
    "My phone is on silent.",
    "I have lived in this flat for two years.",
]


def ticket(rng: random.Random) -> tuple[str, dict]:
    team = rng.choice(list(TEAMS))
    tone = rng.choice(list(TONES))
    urgency = rng.randrange(len(URGENCY))
    name = rng.choice(NAMES)
    keys = [rng.choice(ISSUES[team]), URGENCY[urgency], rng.choice(TONES[tone])]
    rng.shuffle(keys)
    body = keys + rng.sample(TICKET_FILLER, 2) + [name]
    state = {"email": "Hello, " + " ".join(body)}
    return state, {"team": team, "angry": tone == "angry", "urgency": urgency}, keys


def ticket_questions(state: dict, facts: dict) -> list[tuple[dict, int, str]]:
    teams = list(TEAMS)
    return [
        (
            {"t": "choice", "ins": "Which team should handle this support ticket?", "crit": TEAMS},
            teams.index(facts["team"]),
            "routing",
        ),
        (
            {"t": "noul", "ins": "The customer who wrote this is angry."},
            int(facts["angry"]),
            "anger",
        ),
        (
            {"t": "score", "ins": "How urgent is this ticket?", "crit": URGENCY_LEVELS},
            facts["urgency"],
            "urgency",
        ),
    ]


def review(rng: random.Random) -> tuple[str, dict]:
    stars = rng.choice(list(REVIEWS))
    late = rng.random() < 0.5
    keys = [rng.choice(REVIEWS[stars]), rng.choice(DELIVERY_PROBLEMS if late else DELIVERY_FINE)]
    rng.shuffle(keys)
    body = [f"I bought this {rng.choice(PRODUCTS)}."] + keys + rng.sample(REVIEW_FILLER, 2)
    return {"type": "product review", "text": " ".join(body)}, {"stars": stars, "late": late}, keys


def review_questions(state: dict, facts: dict) -> list[tuple[dict, int, str]]:
    levels = ["1 star, very bad", "2 stars, poor", "3 stars, average", "4 stars, good", "5 stars, excellent"]
    return [
        (
            {"t": "score", "ins": "What rating does this review give the product itself?", "crit": levels},
            facts["stars"] - 1,
            "rating",
        ),
        (
            {"t": "noul", "ins": "The review reports a problem with the delivery."},
            int(facts["late"]),
            "delivery",
        ),
    ]


def facts(rng: random.Random) -> tuple[str, dict]:
    people = rng.sample(PEOPLE, 3)
    lives = dict(zip(people, rng.sample(CITIES, 3)))
    works = dict(zip(people, rng.sample(JOBS, 3)))
    pets = dict(zip(people, rng.sample(PETS, 3)))
    def a(job: str) -> str:
        return ("an " if job[0] in "aeiou" else "a ") + job

    sentences = []
    for p in people:
        sentences.append(f"{p} lives in {lives[p]} and works as {a(works[p])}.")
        sentences.append(f"{p} has {pets[p]}.")
    sentences += rng.sample(FACT_FILLER, 2)
    who = rng.choice(people)
    kind = rng.choice(["city", "job"])
    true = rng.random() < 0.5
    if kind == "city":
        city = lives[who] if true else rng.choice([c for c in CITIES if c != lives[who]])
        statement = f"{who} lives in {city}."
    else:
        job = works[who] if true else rng.choice([j for j in JOBS if j != works[who]])
        statement = f"{who} works as {a(job)}."
    key = f"{who} lives in {lives[who]} and works as {a(works[who])}."
    return " ".join(sentences), {"statement": statement, "true": true}, [key]


def fact_questions(state: str, facts: dict) -> list[tuple[dict, int, str]]:
    ins = "According to the passage, this statement is correct: " + facts["statement"]
    return [({"t": "noul", "ins": ins}, int(facts["true"]), "fact check")]


def message(rng: random.Random) -> tuple[str, dict]:
    emotion = rng.choice(list(EMOTIONS))
    key = rng.choice(EMOTIONS[emotion])
    body = [key] + rng.sample(EMOTION_FILLER, 3)
    return {"type": "chat message", "text": " ".join(body)}, {"emotion": emotion}, [key]


def emotion_questions(state: dict, facts: dict) -> list[tuple[dict, int, str]]:
    names = list(EMOTIONS)
    crit = {e: "" for e in names}
    return [
        (
            {"t": "choice", "ins": "Which emotion does the writer mainly feel?", "crit": crit},
            names.index(facts["emotion"]),
            "emotion",
        )
    ]


KINDS = [
    (ticket, ticket_questions, TICKET_FILLER, 90),
    (review, review_questions, REVIEW_FILLER, 50),
    (facts, fact_questions, FACT_FILLER, 50),
    (message, emotion_questions, EMOTION_FILLER, 40),
]


def options(q: dict) -> list[str]:
    """As Laya's `render_options`."""
    t, crit = q["t"], q.get("crit")
    if t == "choice":
        return [k if not v else "%s: %s" % (k, v) for k, v in crit.items()]
    if t == "score":
        return ["level %d: %s" % (i, c) for i, c in enumerate(crit)]
    crit = crit or {}
    return [
        "false: " + (crit.get("false") or "no, the statement does not hold"),
        "true: " + (crit.get("true") or "yes, the statement holds"),
    ]


def serialize(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def build(
    tok,
    state,
    q: dict,
    keys: list[str],
    filler: list[str],
    tokens: int,
    rng: random.Random,
    natural: bool = False,
):
    """As Laya's `build_sequence`, for a question whose options fit, then
    made exactly ``tokens`` long, or with ``natural`` cut at ``tokens`` and
    padded to it. Each of ``keys``, the sentences the answer rests on, must
    be in what is kept."""
    mask, cls, sep, pad = (tok.token_to_id(t) for t in ("[MASK]", "[CLS]", "[SEP]", "[PAD]"))

    def encode(text: str) -> list[int]:
        return tok.encode(text.replace("[MASK]", " "), add_special_tokens=False).ids

    ids = [cls] + encode("%s question: %s" % (q["t"], q["ins"])) + [sep]
    markers = []
    for o in options(q):
        markers.append(len(ids))
        ids += [mask] + encode(" " + o)[:48]
    ids.append(sep)
    room = tokens - len(ids) - 1
    if room < 16:
        raise ValueError(f"the question leaves {room} tokens for the state")
    neutral = [f for f in filler if f not in serialize(state)]
    extra = list(neutral)
    rng.shuffle(extra)
    state_ids = encode(serialize(state))
    while len(state_ids) < room and not natural:
        if not extra:
            # Past about 128 tokens a pool is used up: its sentences again,
            # in another order. They are the ones known not to change the
            # answer.
            if not neutral:
                raise ValueError("a state too short to fill")
            extra = list(neutral)
            rng.shuffle(extra)
        if isinstance(state, dict):
            key = "email" if "email" in state else "text"
            state = dict(state, **{key: state[key] + " " + extra.pop()})
        else:
            state = state + " " + extra.pop()
        state_ids = encode(serialize(state))
    kept = tok.decode(state_ids[:room])
    for key in keys:
        if key not in kept:
            raise ValueError(f"the cut loses {key!r}")
    ids += state_ids[:room] + [sep]
    if pad in ids:
        raise ValueError("a question holds the padding token")
    ids += [pad] * (tokens - len(ids))
    assert len(ids) == tokens
    return ids, markers, state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tokenizer")
    parser.add_argument("out")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--natural", action="store_true", help="each question its own length, padded")
    args = parser.parse_args()

    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    rng = random.Random(args.seed)
    rows = []
    for make, ask, filler, count in KINDS:
        for _ in range(count):
            state, known, keys = make(rng)
            for q, answer, family in ask(state, known):
                ids, markers, full = build(tok, state, q, keys, filler, args.tokens, rng, args.natural)
                rows.append((ids, markers, q, answer, family, full))
    n = len(rows)
    pad = tok.token_to_id("[PAD]")
    lengths = np.array([r[0].index(pad) if pad in r[0] else len(r[0]) for r in rows], dtype=np.int32)
    markers = np.full((n, 6), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        markers[i, : len(row[1])] = row[1]
    np.savez(
        args.out,
        ids=np.array([r[0] for r in rows], dtype=np.int32),
        markers=markers,
        question_type=np.array([QUESTION_TYPES.index(r[2]["t"]) for r in rows], dtype=np.int32),
        answer=np.array([r[3] for r in rows], dtype=np.int32),
        family=np.array([r[4] for r in rows]),
        text=np.array([json.dumps({"q": r[2], "state": r[5]}, ensure_ascii=False) for r in rows]),
        length=lengths,
        pad=np.int32(pad),
    )
    families = sorted({r[4] for r in rows})
    print(f"wrote {args.out}: {n} questions of {args.tokens} tokens, {lengths.min()} to "
          f"{lengths.max()} of their own;",
          ", ".join(f"{f} {sum(r[4] == f for r in rows)}" for f in families))


if __name__ == "__main__":
    main()
