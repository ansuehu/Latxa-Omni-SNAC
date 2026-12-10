import unittest

from dataset_generation import basque_roman
from dataset_generation.basque_roman import spell_roman, value

HAS_SPELLER = (basque_roman.OMNIVOICE_DIR.parent / "vits" / "modulo1y2").exists()


class RomanValueTest(unittest.TestCase):
    def test_values(self):
        for roman, number in [("I", 1), ("IV", 4), ("IX", 9), ("XIV", 14), ("XIX", 19), ("XXI", 21),
                              ("XL", 40), ("MCMXC", 1990)]:
            self.assertEqual(value(roman), number, roman)


@unittest.skipUnless(HAS_SPELLER, "needs Latxa-Omni's modulo1y2 next to this repo")
class SpellRomanTest(unittest.TestCase):
    def check(self, text, expected):
        self.assertEqual(spell_roman(text), expected)

    def test_century(self):
        self.check("XX. mendean bizi gara.", "Hogeigarren mendean bizi gara.")
        self.check("Margolana da. XVI. mendeko lana", "Margolana da. Hamaseigarren mendeko lana")
        self.check("Hau XX. mendean", "Hau hogeigarren mendean")
        self.check("XXI. mendea", "Hogeita batgarren mendea")
        self.check("XIX mendeko etxeak", "Hemeretzigarren mendeko etxeak")

    def test_century_pairs(self):
        self.check("XVII-XVIII mendeetan", "Hamazazpigarren eta hamazortzigarren mendeetan")
        self.check("XIII eta XIV. mendeetan", "Hamahirugarren eta hamalaugarren mendeetan")

    def test_regnal_with_case_ending(self):
        self.check("Luis XIV.ak eraiki zuen", "Luis hamalaugarrenak eraiki zuen")
        self.check("Juan Carlos I.a", "Juan Carlos lehena")
        self.check("Filipo II.aren semea", "Filipo bigarrenaren semea")

    def test_hyphen_suffix_and_bare(self):
        self.check("Mailak I-etik VI-ra doaz", "Mailak batetik seira doaz")
        self.check("Moves III Plana", "Moves hiru Plana")

    def test_left_alone(self):
        for text in ["C. S. Lewis idazlea", "Malcolm X ekintzailea", "CD bat eta DC Comics",
                     "XL tamaina", "Gaur ez dago zenbakirik.", "I love you"]:
            self.check(text, text)


if __name__ == "__main__":
    unittest.main()
