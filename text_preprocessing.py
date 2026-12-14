"""
text_preprocessing.py
---------------------
Text cleaning for the movie overviews:

    lowercasing -> removing punctuation / digits -> tokenization
    -> stop-word removal -> stemming (Porter algorithm)

The Porter stemmer [M. F. Porter, 1980] is implemented here directly, so the
project needs no external NLP download (e.g. NLTK corpora) and gives the same
result on every machine.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | {
    # words that appear in almost every film synopsis and carry no content
    "film", "films", "movie", "movies", "story", "stories", "life", "new", "year", "years",
}
_TOKEN_RE = re.compile(r"[a-z]+")


# ============================================================ Porter stemmer
class PorterStemmer:
    """Compact implementation of the original Porter (1980) stemming algorithm."""

    _VOWELS = set("aeiou")

    def _cons(self, w, i):
        ch = w[i]
        if ch in self._VOWELS:
            return False
        if ch == "y":
            return i == 0 or not self._cons(w, i - 1)
        return True

    def _m(self, stem):
        """Number of VC sequences in the stem ([C](VC)^m[V])."""
        m, i, n = 0, 0, len(stem)
        while i < n and self._cons(stem, i):
            i += 1
        while i < n:
            while i < n and not self._cons(stem, i):
                i += 1
            if i >= n:
                break
            while i < n and self._cons(stem, i):
                i += 1
            m += 1
        return m

    def _has_vowel(self, stem):
        return any(not self._cons(stem, i) for i in range(len(stem)))

    def _double_c(self, w):
        return len(w) >= 2 and w[-1] == w[-2] and self._cons(w, len(w) - 1)

    def _cvc(self, w):
        if len(w) < 3:
            return False
        return (self._cons(w, len(w) - 3) and not self._cons(w, len(w) - 2)
                and self._cons(w, len(w) - 1) and w[-1] not in "wxy")

    def _replace(self, w, rules, min_m):
        for suf, rep in rules:
            if w.endswith(suf):
                stem = w[: len(w) - len(suf)]
                return stem + rep if self._m(stem) > min_m else w
        return w

    def stem(self, w):
        if len(w) <= 2:
            return w
        # step 1a
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith("ies"):
            w = w[:-2]
        elif w.endswith("ss"):
            pass
        elif w.endswith("s"):
            w = w[:-1]
        # step 1b
        flag = False
        if w.endswith("eed"):
            if self._m(w[:-3]) > 0:
                w = w[:-1]
        elif w.endswith("ed") and self._has_vowel(w[:-2]):
            w, flag = w[:-2], True
        elif w.endswith("ing") and self._has_vowel(w[:-3]):
            w, flag = w[:-3], True
        if flag:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif self._double_c(w) and w[-1] not in "lsz":
                w = w[:-1]
            elif self._m(w) == 1 and self._cvc(w):
                w += "e"
        # step 1c
        if w.endswith("y") and self._has_vowel(w[:-1]):
            w = w[:-1] + "i"
        # step 2
        w = self._replace(w, [
            ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
            ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"),
            ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"), ("ator", "ate"),
            ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
            ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble")], 0)
        # step 3
        w = self._replace(w, [
            ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
            ("ical", "ic"), ("ful", ""), ("ness", "")], 0)
        # step 4
        for suf in ("al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment",
                    "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize"):
            if w.endswith(suf):
                stem = w[: len(w) - len(suf)]
                if self._m(stem) > 1 and (suf != "ion" or stem.endswith(("s", "t"))):
                    w = stem
                break
        # step 5
        if w.endswith("e"):
            stem = w[:-1]
            m = self._m(stem)
            if m > 1 or (m == 1 and not self._cvc(stem)):
                w = stem
        if self._m(w) > 1 and self._double_c(w) and w.endswith("l"):
            w = w[:-1]
        return w


_STEMMER = PorterStemmer()
_CACHE: dict = {}


def stem(word: str) -> str:
    """Cached stemming (the vocabulary is much smaller than the token stream)."""
    s = _CACHE.get(word)
    if s is None:
        s = _CACHE[word] = _STEMMER.stem(word)
    return s


# ============================================================ public API
def tokenize(text: str) -> list:
    """Full cleaning pipeline used by the TF-IDF vectorizer."""
    text = str(text).lower()                      # 1. lowercasing
    tokens = _TOKEN_RE.findall(text)              # 2+3. drop punctuation/digits, tokenize
    tokens = [t for t in tokens                   # 4. stop-word and very short token removal
              if t not in STOP_WORDS and len(t) > 2]
    return [stem(t) for t in tokens]              # 5. stemming


def clean_text(text: str) -> str:
    """Readable version of the cleaned text (used for the examples in the report)."""
    return " ".join(tokenize(text))
