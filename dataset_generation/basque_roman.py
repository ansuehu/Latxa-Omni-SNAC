"""Spell out the Roman numerals of a Basque text before TTS.

OmniVoice reads "XX. mendean" letter by letter ("ekitx mendean"). This writes
the Basque words instead, using ``basque_numbers`` from Latxa-Omni for the
numbers themselves:

    XX. mendean               -> hogeigarren mendean
    XVII-XVIII mendeetan      -> hamazazpigarren eta hemezortzigarren mendeetan
    Luis XIV.ak, Juan Carlos I.a -> Luis hamalaugarrenak, Juan Carlos lehena
    I-etik VI-ra              -> batetik seira
    Moves III Plana           -> Moves hiru Plana

Only clear cases are rewritten. A bare numeral counts only after a capitalised
word and only when it is made of I, V and X with 2+ letters, so acronyms such
as CD, DC, XL or CV and names such as Malcolm X stay as they are.

    python dataset_generation/basque_roman.py "XIX. mendeko Ingalaterra"
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

OMNIVOICE_DIR = Path(os.environ.get("LATXA_OMNI_DIR", Path(__file__).resolve().parents[2] / "Latxa-Omni")) \
    / "dataset_generation/omnivoice"

# A well-formed numeral up to 3999; the lookahead keeps it from matching "".
ROMAN = r"(?=[MDCLXVI])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
VALUES = {"M": 1000, "D": 500, "C": 100, "L": 50, "X": 10, "V": 5, "I": 1}
LOWER = r"[a-zà-ÿ]"

# "XVII-XVIII mendeetan", "XIII eta XIV. mendeetan"
CENTURY_PAIR = re.compile(rf"\b({ROMAN})\.?(?:\s*-\s*|\s+(eta|edo)\s+)({ROMAN})\.?(?=\s+mende)")
# "XX. mendean", "I. kapitulua"
ORDINAL = re.compile(rf"\b({ROMAN})\.(?=\s+{LOWER})")
# "XX mendean"
CENTURY = re.compile(rf"\b({ROMAN})(?=\s+mende)")
# "Luis XIV.ak", "Juan Carlos I.a"
ARTICLE = re.compile(rf"\b({ROMAN})\.(a{LOWER}*)\b")
# "I-etik VI-ra"
HYPHEN_SUFFIX = re.compile(rf"\b([IVX]+)-({LOWER}+)\b")
# "Moves III Plana", "The Elder Scrolls VI"
BARE = re.compile(r"(\b[A-ZÀ-Þ][\w'’-]*) +([IVX]{2,})\b(?![.\w-])")


def value(roman: str) -> int:
    total = 0
    for letter, following in zip(roman, roman[1:] + " "):
        v = VALUES[letter]
        total += -v if following != " " and VALUES[following] > v else v
    return total


def _numbers():
    if str(OMNIVOICE_DIR) not in sys.path:
        sys.path.insert(0, str(OMNIVOICE_DIR))
    import basque_numbers

    return basque_numbers


def _single_letter_initial(roman: str) -> bool:
    # "C. S. Lewis", "M. Luther": initials, not numerals.
    return roman in ("C", "D", "L", "M")


def spell_roman(text: str) -> str:
    if not re.search(r"[IVXLCDM]", text):
        return text
    num = _numbers()

    def ordinal(roman: str) -> str:
        return num.ordinal(str(value(roman)))

    def cardinal(roman: str) -> str:
        return num.cardinal(str(value(roman)))

    def sentence_case(m: re.Match, words: str) -> str:
        # "... margolana. XVI. mendeko" -> "... margolana. Hamaseigarren mendeko"
        before = m.string[: m.start()].rstrip()
        return words[:1].upper() + words[1:] if not before or before[-1] in ".!?:" else words

    text = CENTURY_PAIR.sub(lambda m: sentence_case(m, f"{ordinal(m[1])} {m[2] or 'eta'} {ordinal(m[3])}"), text)
    text = ARTICLE.sub(lambda m: m[0] if _single_letter_initial(m[1]) else sentence_case(m, ordinal(m[1]) + m[2]), text)
    text = ORDINAL.sub(lambda m: m[0] if _single_letter_initial(m[1]) else sentence_case(m, ordinal(m[1])), text)
    text = CENTURY.sub(lambda m: m[0] if _single_letter_initial(m[1]) else sentence_case(m, ordinal(m[1])), text)
    text = HYPHEN_SUFFIX.sub(lambda m: sentence_case(m, num.attach(cardinal(m[1]), m[2])), text)
    return BARE.sub(lambda m: f"{m[1]} {cardinal(m[2])}", text)


if __name__ == "__main__":
    for arg in sys.argv[1:] or [line.rstrip("\n") for line in sys.stdin]:
        print(spell_roman(arg))
