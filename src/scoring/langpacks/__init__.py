from .base import LanguagePack
from .ja import JapanesePack

_REGISTRY: dict[str, LanguagePack] = {
    "ja": JapanesePack(),
}


def get_langpack(code: str) -> LanguagePack:
    pack = _REGISTRY.get(code)
    if pack is None:
        raise ValueError(f"Unsupported language: {code}")
    return pack
