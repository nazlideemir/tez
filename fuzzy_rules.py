"""Zero-order Sugeno fuzzy rules for IP, GO and CE_O.

Cue lists and rules follow the coding criteria (Cardon et al. 2009/2013, Delmar & Wiklund 2008,
Kirchherr et al. 2017) and the 0 / 0.33 / 0.67 / 1 scale of ip_ceo_fuzzy_pilot.md. Nothing here is
fitted to labels automatically. The lists were revised once after reading errors on the v9 training rows,
before any test row was scored. Each cue has a membership in [0, 1]; a sentence takes the strongest cue (max),
AND is the product, NOT is 1 - x, and a passage takes its strongest sentence.
"""

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Midpoint between "indirect evidence" (0.33) and "clear evidence" (0.67) on the pilot scale.
CUTOFF = 0.5
MAX_WORDS = 40

CUES = {
    "label_ip": {
        "affect": {
            1.0: r"love[ds]?|loving|passion\w*|thrill\w*|obsess\w*|fascinat\w*|favou?rite|joy\w*|excit\w*|addict\w*",
            0.7: r"enjoy\w*|fun|proud|inspir\w*|happ(?:y|iest)|delight\w*|special|magic\w*|amazing|satisf\w*|curio\w*",
            0.4: r"like to|interest\w*|motivat\w*|compelled",
        },
        "identity": {
            1.0: r"(?:i am|i'm|as|became|become|being|call(?:ed)? me) an? (?:\w+ )?(?:inventor|maker|tinkerer|scientist|innovator)"
                 r"|born (?:inventor|to invent)|who i am|part of me|my (?:calling|identity|life's work)",
        },
        "invention": {
            1.0: r"invent\w*|prototyp\w*|tinker\w*",
            0.7: r"new (?:ideas?|things?|products?|technolog\w+|solutions?|ways?|devices?)|experiment\w*"
                 r"|(?:build|creat|design|mak|develop)(?:e|es|ing)? (?:\w+ ){0,2}(?:things|stuff|devices?|gadgets?|something)"
                 r"|solv(?:e|es|ing) (?:\w+ ){0,2}problems?",
            0.4: r"innovat\w*|build(?:ing)?|creat(?:e|ing)|design(?:ing)?|engineer(?:ing)?",
        },
        "personal": {1.0: r"i|i'm|i've|i'd|my|me|myself|we|we're|we've|our|us"},
    },
    "label_go": {
        "growth": {
            1.0: r"scal(?:e|ing) (?:up|the|our|this|to|something|globally)|scale|scaling|expan(?:d|ds|ding|sion)"
                 r"|new (?:markets?|countries|regions?|locations?|stores?)|market share|growth|grow(?:ing)?"
                 r"|go(?:ing)? (?:global|international)"
                 r"|(?:enter|explor|captur|tak|dominat|reach)(?:e|es|ing)? (?:\w+ ){0,6}markets?|diversif\w*",
            0.7: r"(?:more|new|million|thousand|billion)s? (?:of )?(?:customers|users|clients)|(?:increase|double|triple) \w+"
                 r"|(?:big|bigger|large|larger|huge|giant) (?:market|company|business)|revenue|monopoly|roll(?:ing)? out",
            0.4: r"kpis?|metrics?|sales|markets?|raise|hire|hiring|launch\w*",
        },
        "intent": {
            1.0: r"(?:we|i|they|company) (?:want|plan|aim|intend|hope)s?|plan(?:s|ning)? to|aim(?:s|ing)? to|goals?|targets?"
                 r"|ambition\w*|vision|mission|(?:our|my|the) (?:next|plan|aim)|intend\w*|we(?:'ll| will)|we(?:'re| are) going to",
            0.7: r"want(?:s)? to|going to|gonna|will|future|next|looking to|hope to|should|need to|focus(?:ed|ing)? on",
            0.4: r"wanna|would like|try(?:ing)? to|can",
        },
        "history": {
            1.0: r"grew|increased|rose|expanded|scaled|doubled|tripled|has grown|have grown|was up|compared (?:to|with)"
                 r"|(?:in|since|during|by) (?:fiscal )?(?:19|20)\d\d",
        },
    },
    "label_ceo": {
        "practice": {
            1.0: r"refurbish\w*|remanufactur\w*|repair\w*|re-?us(?:e|es|ed|ing|able)|take-?back|taken? back|buy-?back"
                 r"|bring back|upcycl\w*|upcraft\w*|refill\w*|returnable|second (?:life|hand)|second-hand|repurpos\w*|resale"
                 r"|resell\w*|resold|disassembl\w*|regenerat\w* (?:fib|material)\w*",
            0.8: r"recycl\w*|reclaim\w*|recover(?:s|ed|ing)? (?:\w+ ){0,3}(?:materials?|waste|parts?|metals?|bicycles)"
                 r"|discarded|leftovers?|offcuts?|scraps?|surplus\w*|compost\w*|zero-waste|deposit scheme"
                 r"|(?:from|into|used|using|collect\w*) (?:\w+ ){0,3}waste|used (?:\w+ ){1,3}into",
            # Ambiguous outside product contexts, so these alone stay under the cutoff.
            0.4: r"borrow\w*|leas(?:e|es|ing)|rent(?:s|al|ing)?|longevity|lifetime|end-of-life|end of life|no longer need",
        },
        "general": {
            1.0: r"circular\w*|sustainab\w*|eco-?friendly|environment\w*|climate|carbon|green\w*|waste|planet",
        },
        "hedge": {
            1.0: r"explor(?:e|es|ing) (?:\w+ ){0,6}(?:opportunit\w+|options?|ways?|how|concepts?)|exploring|looking (?:at|into)"
                 r"|consider(?:s|ing)|investigat\w*|opportunities (?:to|for)",
            0.6: r"could|might|may|would",
        },
    },
}
NEGATION = re.compile(r"\b(?:not|never|no|don't|doesn't|didn't|isn't|wasn't|can't|won't|without)(?:\s+\S+){0,2}\s*$")
COMPILED = {label: {cue: [(degree, re.compile(rf"(?<![\w'])(?:{pattern})(?![\w'])"))
                          for degree, pattern in levels.items()]
                    for cue, levels in cues.items()} for label, cues in CUES.items()}


def sentences(text):
    text = text.casefold().replace("’", "'")
    for part in re.split(r"(?<=[.!?;])\s+|\n+", text):
        words = part.split()
        for start in range(0, len(words), MAX_WORDS):
            yield " ".join(words[start:start + MAX_WORDS])


def membership(sentence, levels):
    """Strongest non-negated cue. A cue directly after a negation counts as absent."""
    return max((degree for degree, pattern in levels for match in pattern.finditer(sentence)
                if not NEGATION.search(sentence[:match.start()])), default=0.0)


def sugeno(rules):
    """Firing-strength weighted average of the rule outputs."""
    total = sum(strength for strength, _ in rules)
    return sum(strength * output for strength, output in rules) / total if total else 0.0


def infer(label, m):
    """Rule base. Antecedents of each construct form a complete partition."""
    if label == "label_ip":
        # Positive feeling or identity must attach to inventing; personal voice separates 0.67 from 1.
        tie = max(m["affect"], m["identity"])
        v, p = m["invention"], m["personal"]
        return sugeno([(v * tie * p, 1.0), (v * tie * (1 - p), 0.67),
                       (v * (1 - tie), 0.33 * p), (1 - v, 0.0)])
    if label == "label_go":
        # Realised past growth alone is not a growth intention (Delmar & Wiklund 2008).
        g, i, h = m["growth"], m["intent"], m["history"]
        return sugeno([(g * i * (1 - h), 1.0), (g * i * h, 0.67),
                       (g * (1 - i) * (1 - h), 0.33), (g * (1 - i) * h, 0.0), (1 - g, 0.0)])
    # Concrete circular practice is high; hedged plans or general sustainability talk stay at 0.33.
    c, s, h = m["practice"], m["general"], m["hedge"]
    return sugeno([(c * (1 - h), 1.0), (c * h, 0.33), ((1 - c) * s, 0.33), ((1 - c) * (1 - s), 0.0)])


def explain(label, text):
    """Best sentence with its memberships and degree."""
    best = None
    for sentence in sentences(text):
        m = {cue: membership(sentence, levels) for cue, levels in COMPILED[label].items()}
        degree = infer(label, m)
        if best is None or degree > best["degree"]:
            best = {"degree": degree, "memberships": m, "sentence": sentence}
    return best or {"degree": 0.0, "memberships": dict.fromkeys(CUES[label], 0.0), "sentence": ""}


def degrees(label, texts):
    return np.array([explain(label, text)["degree"] for text in texts])


class FuzzyFeatures(BaseEstimator, TransformerMixin):
    """Passage degree plus the memberships of its best sentence. Stateless, so folds cannot leak."""

    def __init__(self, label):
        self.label = label

    def fit(self, texts, y=None):
        return self

    def transform(self, texts):
        found = [explain(self.label, text) for text in texts]
        return np.array([[item["degree"], *(item["memberships"][cue] for cue in CUES[self.label])]
                         for item in found])
