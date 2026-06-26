from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class WordEntry:
    surface: str
    lemma: str
    freq_rank: int | None
    level: str | None


@dataclass
class Token:
    surface: str
    lemma: str
    pos: str
    is_content: bool
    is_proper_noun: bool
    is_numeric: bool


class LanguagePack(ABC):
    @abstractmethod
    def tokenize(self, text: str) -> list[Token]:
        """Tokenize text; returns Token list with lemmas and POS flags."""
        ...

    @abstractmethod
    def normalize_word(self, word: str) -> str:
        """Return the lemma of a single surface word."""
        ...

    @abstractmethod
    def lookup(self, surface: str) -> WordEntry | None:
        """Look up a word; returns None if not found."""
        ...

    @abstractmethod
    def lookup_level(self, lemma: str) -> str | None:
        """Return JLPT level ('n5'|'n4'|'n3'|'n2'|'n1') for lemma, or None if unknown."""
        ...

    @abstractmethod
    def grammar_patterns(self) -> list[str]:
        """Return list of grammar point pattern identifiers."""
        ...

    @abstractmethod
    def scale_definition(self) -> dict:
        """Return scale metadata for this language."""
        ...
