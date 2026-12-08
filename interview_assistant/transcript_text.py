from __future__ import annotations

import re
from difflib import SequenceMatcher


NOISE_HALLUCINATIONS = (
    "谢谢观看",
    "感谢观看",
    "请不吝点赞",
    "点赞订阅",
    "字幕由",
    "amara.org",
    "ご視聴ありがとうございました",
    "thanks for watching",
)

COMMON_TERM_ALIASES = {
    "bmr25": "BM25",
    "bm二十五": "BM25",
    "lang graff": "LangGraph",
    "lang graph": "LangGraph",
    "graph rag": "GraphRAG",
    "deep seek": "DeepSeek",
}

def _parse_lexicon(specification: str) -> tuple[list[str], dict[str, str]]:
    terms: list[str] = []
    aliases = dict(COMMON_TERM_ALIASES)
    for item in re.split(r"[,，;；\s]+", specification.strip()):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            wrong, correct = (part.strip() for part in item.split("=", 1))
            if wrong and correct:
                aliases[wrong.lower()] = correct
                terms.append(correct)
        else:
            terms.append(item)
    return list(dict.fromkeys(terms)), aliases


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def correct_domain_terms(text: str, specification: str) -> tuple[str, list[tuple[str, str]]]:
    terms, aliases = _parse_lexicon(specification)
    corrected = text
    corrections: list[tuple[str, str]] = []

    # Join spelled-out tokens such as "B M R 25" before fuzzy matching.
    corrected = re.sub(
        r"(?<![A-Za-z0-9])((?:[A-Za-z]\s+){1,6}(?:[A-Za-z]|\d{1,3}))(?![A-Za-z0-9])",
        lambda match: re.sub(r"\s+", "", match.group(1)),
        corrected,
    )

    for wrong, canonical in aliases.items():
        prefix = r"(?<![A-Za-z0-9])" if wrong[:1].isascii() and wrong[:1].isalnum() else ""
        suffix = r"(?![A-Za-z0-9])" if wrong[-1:].isascii() and wrong[-1:].isalnum() else ""
        pattern = re.compile(prefix + re.escape(wrong) + suffix, re.IGNORECASE)
        matched = pattern.search(corrected)
        if matched:
            original = matched.group(0)
            corrected = pattern.sub(canonical, corrected)
            if original.lower() != canonical.lower():
                corrections.append((original, canonical))

    candidates = [
        term
        for term in terms
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9.+#-]{2,}", term)
    ]
    fuzzy_candidates = [
        term
        for term in candidates
        if not (term.isalpha() and len(term) <= 4)
    ]
    def replace_token(match: re.Match) -> str:
        token = match.group(0)
        lowered = token.lower()
        if any(lowered == term.lower() for term in candidates):
            return next(term for term in candidates if lowered == term.lower())
        best_term = ""
        best_ratio = 0.0
        for term in fuzzy_candidates:
            term_lower = term.lower()
            length = max(len(lowered), len(term_lower))
            if abs(len(lowered) - len(term_lower)) > max(1, length // 4):
                continue
            distance = _edit_distance(lowered, term_lower)
            if distance > max(1, length // 4):
                continue
            ratio = SequenceMatcher(None, lowered, term_lower).ratio()
            if ratio > best_ratio:
                best_term, best_ratio = term, ratio
        if best_term and best_ratio >= 0.82:
            corrections.append((token, best_term))
            return best_term
        return token

    corrected = re.sub(r"[A-Za-z][A-Za-z0-9.+#-]{2,}", replace_token, corrected)
    return corrected, list(dict.fromkeys(corrections))


def clean_transcript(text: str) -> str:
    cleaned = " ".join(text.replace("\u3000", " ").split()).strip()
    lowered = cleaned.lower()

    # ASR models occasionally emit a whole stock outro while hearing silence.
    # A real interviewer can also *mention* that phrase (for example when
    # debugging Whisper), so only drop text whose meaningful content is mostly
    # made from known hallucination phrases.
    normalized_noise_text = "".join(character for character in lowered if character.isalnum())
    residual = normalized_noise_text
    matched_noise = False
    for phrase in NOISE_HALLUCINATIONS:
        normalized_phrase = "".join(character for character in phrase.lower() if character.isalnum())
        if normalized_phrase and normalized_phrase in residual:
            matched_noise = True
            residual = residual.replace(normalized_phrase, "")
    if matched_noise and len(residual) <= max(4, round(len(normalized_noise_text) * 0.35)):
        return ""
    content_chars = [
        char
        for char in lowered
        if char.isalnum() or "\u4e00" <= char <= "\u9fff"
    ]
    if len(content_chars) < 2:
        return ""
    if len(content_chars) >= 8 and len(set(content_chars)) <= 2:
        return ""
    return cleaned
