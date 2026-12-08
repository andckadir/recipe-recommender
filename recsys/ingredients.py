"""Ingredient name normalisation (used by scripts/02_preprocess.py and scripts/04_build_cb_features.py).

normalise(name)  -> cleaned full name, e.g. "Boneless Skinless Chicken Breast Halves" -> "boneless skinless chicken breast half"
core(name)       -> the name without preparation / size / freshness words, e.g. -> "chicken breast"
tokens(name)     -> the content words of the name, e.g. -> ["chicken", "breast"]

Why not lemmatise every word (the first version did): simplemma treats recipe adjectives and nouns as verbs
("seasoning" -> "season", "shortening" -> "shorten", "topping" -> "top", "dill weed" -> "dill wee",
"creamed corn" -> "cream corn", "mixed" -> "mixe") and gets some plurals wrong ("leaves" -> "leave",
"halves" -> "halve"). Now only plural nouns (words ending in -s) are lemmatised, with a few fixed exceptions,
and proper-noun results ("brussels" -> "Brussels") are ignored.
"""
import re
import simplemma

PLURAL_FIX = {"leaves": "leaf", "halves": "half", "loaves": "loaf", "knives": "knife", "bitters": "bitters",
              "fries": "fries", "grits": "grits", "greens": "greens", "brussels": "brussels", "molasses": "molasses",
              "swiss": "swiss", "mms": "mms", "oats": "oats"}
# words that describe preparation, size, freshness or diet version, not the ingredient itself
DESCRIPTORS = set("""fresh freshly dried dry frozen thawed canned can jarred bottled packaged prepared chopped diced sliced minced
shredded grated crushed cooked uncooked raw boneless skinless large small medium extra jumbo virgin lean low fat free
nonfat reduced sodium light lite fine finely coarse coarsely kosher whole plain unsalted salted sweetened unsweetened
packed firmly lightly toasted boiling cold warm softened melted beaten peeled seeded pitted halved quartered cubed
organic baby ground good quality fat-free low-fat of and or to taste for frying""".split())
_cache = {}


def _token(t):
    if t in PLURAL_FIX:
        return PLURAL_FIX[t]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        lem = simplemma.lemmatize(t, lang="en")
        if lem.islower():                       # "Brussels", "Texas": proper nouns are left as written
            return lem
    return t


def normalise(name):
    if name not in _cache:
        toks = re.sub(r"[^a-z\s]", " ", str(name).lower()).split()
        _cache[name] = " ".join(_token(t) for t in toks)
    return _cache[name]


def core(norm_name):
    """Normalised name -> name without descriptor words ("half and half" stays as it is)."""
    if "half and half" in norm_name:
        return "half and half"
    toks = [t for t in norm_name.split() if t not in DESCRIPTORS and t != "half"]
    if toks[-2:] == ["garlic", "clove"]:
        toks = toks[:-1]
    return " ".join(toks) or norm_name


def tokens(norm_name):
    return [t for t in core(norm_name).split() if len(t) > 2]
