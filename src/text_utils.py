import re
from functools import lru_cache

import polars as pl
import Stemmer

TOKEN_RE = re.compile(r"[а-яa-z]+|[0-9]+")
RU_STEMMER = Stemmer.Stemmer("russian")

_RU_TO_LAT = dict(
    zip(
        "абвгдежзийклмнопрстуфхцчшщъыьэюя",
        [
            "a", "b", "v", "g", "d", "e", "zh", "z", "i", "i", "k",
            "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "h",
            "ts", "ch", "sh", "sh", "", "y", "", "e", "yu", "ya",
        ],
    )
)
TRANSLIT = str.maketrans(_RU_TO_LAT)


def adjust_pctr(col):
    # на [0.23, 0.28) зависимость pctr с таргетом инвертирована
    return pl.when(col.is_between(0.23, 0.28, closed="left")).then(0.51 - col).otherwise(col)


@lru_cache(maxsize=90000)
def stem_word(w):
    if len(w) < 4 or w.isdecimal():
        return w
    return RU_STEMMER.stemWord(w)


def extract_words(text):
    clean = (text or "").lower().replace("ё", "е").replace("[скрыто]", " ")
    return TOKEN_RE.findall(clean)


@lru_cache(maxsize=90000)
def norm_token(w):
    t = stem_word(w).translate(TRANSLIT)
    return t.replace("ck", "k").replace("ph", "f").replace("kh", "h").replace("shch", "sh")


@lru_cache(maxsize=180000)
def tokenize_norm(text):
    return tuple(filter(None, (norm_token(w) for w in extract_words(text))))


def char_trigrams(tokens):
    # числа оставляем целиком, чтобы 12/13 или 128/256 не пересекались по подстрокам
    grams = set()
    for w in tokens:
        if w.isdecimal():
            grams.add("#" + w)
        else:
            t = "^" + w.translate(TRANSLIT)
            if len(t) < 3:
                grams.add(t)
            for i in range(len(t) - 2):
                grams.add(t[i : i + 3])
    return grams
