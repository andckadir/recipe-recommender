"""Ingredient normalisation (recsys/ingredients.py). Run from the project root: python tests/test_ingredients.py"""
import sys; sys.path.insert(0, ".")
from recsys.ingredients import normalise, core, tokens

cases = {  # raw ingredient -> (normalised, core)
    "Boneless Skinless Chicken Breast Halves": ("boneless skinless chicken breast half", "chicken breast"),
    "bay leaves": ("bay leaf", "bay leaf"),
    "dill weed": ("dill weed", "dill weed"),                     # was "dill wee"
    "seasoning salt": ("seasoning salt", "seasoning salt"),       # was "season salt"
    "vegetable shortening": ("vegetable shortening", "vegetable shortening"),   # was "vegetable shorten"
    "creamed corn": ("creamed corn", "creamed corn"),             # was "cream corn" (= cream)
    "frozen mixed vegetables": ("frozen mixed vegetable", "mixed vegetable"),   # was "freeze mixe vegetable"
    "garlic cloves": ("garlic clove", "garlic"),
    "half-and-half": ("half and half", "half and half"),
    "fat free half-and-half": ("fat free half and half", "half and half"),
    "pecan halves": ("pecan half", "pecan"),
    "Brussels sprouts": ("brussels sprout", "brussels sprout"),
    "ground cumin": ("ground cumin", "cumin"),
    "canned tomatoes": ("canned tomato", "tomato"),
    "extra virgin olive oil": ("extra virgin olive oil", "olive oil"),
    "molasses": ("molasses", "molasses"),
    "hummus": ("hummus", "hummus"),
}
for raw, (n, c) in cases.items():
    assert normalise(raw) == n, (raw, normalise(raw), n)
    assert core(normalise(raw)) == c, (raw, core(normalise(raw)), c)
assert tokens(normalise("Boneless Skinless Chicken Breast Halves")) == ["chicken", "breast"]
assert tokens(normalise("M&Ms")) == []                      # too short to be a content word
print("ingredient normalisation tests passed:", len(cases), "cases")
