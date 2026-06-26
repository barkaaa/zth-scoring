import re
from collections import Counter

from ..langpacks.base import LanguagePack, Token
from ..schemas import Stats, VocabDistribution, VocabItem

_SENT_SPLITTER = re.compile(r"[。！？!?]")
_KANJI_RE = re.compile(r"[一-鿿]")


class ObjectiveFeatureExtractor:
    def __init__(self, langpack: LanguagePack) -> None:
        self._langpack = langpack

    def extract(self, text: str) -> dict:
        tokens = self._langpack.tokenize(text)
        content_tokens = [t for t in tokens if t.is_content]
        # vocab_profile: content words only, proper nouns and numerics excluded
        vocab_tokens = [t for t in content_tokens if not t.is_proper_noun and not t.is_numeric]

        counts: Counter[str] = Counter(t.lemma for t in vocab_tokens)
        vocab_profile = [VocabItem(lemma=lemma, count=c) for lemma, c in counts.most_common()]

        sentences = [s for s in _SENT_SPLITTER.split(text) if s.strip()]
        avg_sentence_len = len(tokens) / len(sentences) if sentences else 0.0

        kanji_density = len(_KANJI_RE.findall(text)) / len(text) if text else 0.0

        total_content = len(content_tokens)
        ttr = len(set(t.lemma for t in content_tokens)) / total_content if total_content else 0.0

        return {
            "stats": Stats(
                avg_sentence_len=avg_sentence_len,
                kanji_density=kanji_density,
                ttr=ttr,
                jreadability=None,
            ),
            "vocab_profile": vocab_profile,
            "vocab_distribution": self._compute_vocab_distribution(vocab_tokens),
        }

    def _compute_vocab_distribution(self, vocab_tokens: list[Token]) -> VocabDistribution:
        if not vocab_tokens:
            return VocabDistribution(n5=0.0, n4=0.0, n3=0.0, n2_plus=0.0, unknown=0.0)

        n5 = n4 = n3 = n2_plus = unknown = 0
        for t in vocab_tokens:
            level = self._langpack.lookup_level(t.lemma)
            if level == "n5":
                n5 += 1
            elif level == "n4":
                n4 += 1
            elif level == "n3":
                n3 += 1
            elif level in ("n2", "n1"):
                n2_plus += 1
            else:
                unknown += 1

        total = len(vocab_tokens)
        return VocabDistribution(
            n5=n5 / total,
            n4=n4 / total,
            n3=n3 / total,
            n2_plus=n2_plus / total,
            unknown=unknown / total,
        )
