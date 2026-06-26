import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from sudachipy import dictionary, tokenizer

from .. import ANALYZER_VERSION
from .base import LanguagePack, Token, WordEntry

# SplitMode.B: phrase-level split — closest to learner vocabulary granularity.
# A is too fine-grained (splits compounds), C is too coarse (keeps whole phrases).
TOKENIZE_MODE = tokenizer.Tokenizer.SplitMode.B

_CONTENT_POS = {"名詞", "動詞", "形容詞", "形状詞", "副詞"}

# Input hygiene before Sudachi tokenization. These patterns remove structural
# residue from copied web/Markdown text without deleting normal Japanese words.
_MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*]\([^)]*\)")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)]\([^)]*\)")
_URL_RE = re.compile(r"https?://[^\s\])）>]+")
_MARKDOWN_LINE_PREFIX_RE = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s*|[-*+]\s+|\d+[.)]\s+|>\s*)")
_MARKDOWN_CODE_MARK_RE = re.compile(r"`+")
_SINGLE_ASCII_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])")
_ASCII_ALPHA_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]+)(?![A-Za-z0-9])")
_ASCII_ABBREVIATION_ALLOWLIST = frozenset({
    "AI",
    "CNN",
    "DNA",
    "G7",
    "NHK",
    "PC",
    "SNS",
    "TV",
})

# Compound-particle fragments: lemmas that surface as verbs/adjectives under SplitMode.B
# when they form functional expressions (について/に対して/によって/として/という/における/
# に関して).  We suppress is_content for these so they never enter vocab_profile.
#
# Known trade-off: true verbal uses of 付く/言う/依る/為る/置く/対する/関する are also
# suppressed.  The systematic distortion of counting compound-particle fragments as unknown
# hard words (wrong direction, high frequency) is far worse than silently omitting a handful
# of genuine content verbs (low frequency in studied texts), so we accept the loss.
# Modifying this set must bump ANALYZER_VERSION.
FUNCTIONAL_LEMMAS: frozenset[str] = frozenset({
    "つく",    # について (に+つい+て → normalized: つく)
    "対する",  # に対して / に対する
    "よる",    # によって / による
    "為る",    # として (と+し+て → normalized: 為る)
    "言う",    # という (と+いう)
    "おく",    # における (に+おけ+る → normalized: おく)
    "関する",  # に関して / に関する
})

# n5 is simplest (priority 5 wins over n1 priority 1).
_LEVEL_PRIORITY: dict[str, int] = {"n1": 1, "n2": 2, "n3": 3, "n4": 4, "n5": 5}

_DEFAULT_JLPT_DIR = Path(__file__).parent / "data" / "jlpt"


def preprocess_text(text: str) -> str:
    """Remove copied web/Markdown noise, then apply the established text normalization."""
    text = _strip_non_language_noise(text)
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def _strip_non_language_noise(text: str) -> str:
    text = _MARKDOWN_IMAGE_RE.sub(" ", text)
    text = _MARKDOWN_LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub(" ", text)
    text = _MARKDOWN_LINE_PREFIX_RE.sub("", text)
    text = _MARKDOWN_CODE_MARK_RE.sub("", text)
    text = _SINGLE_ASCII_LETTER_RE.sub(" ", text)
    return _ASCII_ALPHA_TOKEN_RE.sub(_replace_ascii_noise_token, text)


def _replace_ascii_noise_token(match: re.Match[str]) -> str:
    token = match.group(1)
    if token in _ASCII_ABBREVIATION_ALLOWLIST:
        return token
    if len(token) >= 2 and token.isupper():
        return token
    return " "


class JapanesePack(LanguagePack):
    """Japanese language pack backed by Sudachi (SplitMode.B).

    The ``_tokenizer`` instance is NOT thread-safe; the current single-process
    synchronous deployment makes this acceptable.
    # TODO(後続): 多线程场景需按线程持有 tokenizer 实例。
    """

    def __init__(self, jlpt_data_dir: Path | None = None) -> None:
        self._dict = dictionary.Dictionary()
        self._tokenizer = self._dict.create(mode=TOKENIZE_MODE)
        self._jlpt_data_dir = Path(jlpt_data_dir) if jlpt_data_dir is not None else _DEFAULT_JLPT_DIR
        self._jlpt_index: dict[str, str] | None = None  # None = not yet loaded

    def tokenize(self, text: str) -> list[Token]:
        text = preprocess_text(text)
        tokens: list[Token] = []
        for m in self._tokenizer.tokenize(text):
            pos = m.part_of_speech()
            major = pos[0]
            minor1 = pos[1]
            lemma = m.normalized_form()
            tokens.append(Token(
                surface=m.surface(),
                lemma=lemma,
                pos=major,
                is_content=major in _CONTENT_POS and lemma not in FUNCTIONAL_LEMMAS,
                is_proper_noun=minor1 == "固有名詞",
                is_numeric=minor1 == "数詞",
            ))
        return tokens

    def normalize_word(self, word: str) -> str:
        tokens = self.tokenize(word)
        if not tokens:
            return word
        for t in tokens:
            if t.is_content:
                return t.lemma
        return tokens[0].lemma

    def lookup_level(self, lemma: str) -> str | None:
        if self._jlpt_index is None:
            self._jlpt_index = self._load_jlpt_index()
        return self._jlpt_index.get(lemma)

    def lookup(self, surface: str) -> WordEntry | None:
        return None

    def grammar_patterns(self) -> list[str]:
        return []

    def scale_definition(self) -> dict:
        return {"name": "zth_v1", "levels": 10}

    # ── JLPT index loading ────────────────────────────────────────────────────

    def _load_jlpt_index(self) -> dict[str, str]:
        data_file = self._jlpt_data_dir / "words.tsv"
        if not data_file.exists():
            raise FileNotFoundError(
                f"JLPT word list not found: {data_file}. "
                f"Place words.tsv in {self._jlpt_data_dir}"
            )

        data_hash = _hash_file(data_file)
        cache_file = self._jlpt_data_dir / ".jlpt_cache.json"

        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if (cached.get("version") == ANALYZER_VERSION
                        and cached.get("data_hash") == data_hash):
                    return cached["index"]
            except (json.JSONDecodeError, KeyError):
                pass  # corrupted cache — rebuild below

        index = self._build_index(data_file)

        try:
            cache_file.write_text(
                json.dumps(
                    {"version": ANALYZER_VERSION, "data_hash": data_hash, "index": index},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass  # cache write failure is non-fatal

        return index

    def _build_index(self, data_file: Path) -> dict[str, str]:
        """Normalize every word-list entry via Sudachi and index lemma → simplest level."""
        index: dict[str, str] = {}
        with data_file.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                word = (row.get("word") or "").strip()
                level = (row.get("level") or "").strip().lower()
                if not word or level not in _LEVEL_PRIORITY:
                    continue
                norm = self.normalize_word(word)
                if not norm:
                    continue
                existing = index.get(norm)
                # Keep the simplest level (highest priority number = simplest = n5 beats n1).
                if existing is None or _LEVEL_PRIORITY[level] > _LEVEL_PRIORITY[existing]:
                    index[norm] = level
        return index


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
