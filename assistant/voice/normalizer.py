from __future__ import annotations

import re

_SENTENCE_ENDINGS = ".!?"
_CLOSING_MARKS = ")]}*_`\"'"
_ABBREVIATIONS = ("e.g.", "i.e.", "mr.", "mrs.", "ms.", "dr.", "prof.", "vs.")
_ACRONYMS = {
    "API": "A P I",
    "CLI": "C L I",
    "CPU": "C P U",
    "GPU": "G P U",
    "HTTP": "H T T P",
    "HTTPS": "H T T P S",
    "JSON": "J S O N",
    "MCP": "M C P",
    "SQL": "S Q L",
    "STT": "S T T",
    "TTS": "T T S",
    "URL": "U R L",
    "VAD": "V A D",
}


def _is_abbreviation(text: str, period_index: int) -> bool:
    suffix = text[max(0, period_index - 8) : period_index + 1].casefold()
    return any(suffix.endswith(abbreviation) for abbreviation in _ABBREVIATIONS)


def _sentence_boundary(text: str) -> int | None:
    in_fence = False
    in_inline_code = False
    index = 0
    while index < len(text):
        if (index == 0 or text[index - 1] == "\n") and text.startswith("```", index):
            in_fence = not in_fence
            index += 3
            continue
        if in_fence:
            index += 1
            continue
        if text[index] == "`":
            in_inline_code = not in_inline_code
            index += 1
            continue
        if (
            not in_inline_code
            and text[index] in _SENTENCE_ENDINGS
            and not _is_abbreviation(text, index)
        ):
            end = index + 1
            while end < len(text) and text[end] in _CLOSING_MARKS:
                end += 1
            if end < len(text) and text[end].isspace():
                return end
        index += 1
    return None


def _spoken_url(url: str) -> str:
    cleaned = url.rstrip(".,;:!?")
    suffix = url[len(cleaned) :]
    spoken = re.sub(r"^https?://", "", cleaned, flags=re.IGNORECASE)
    spoken = spoken.replace("www.", "W W W dot ")
    spoken = spoken.replace(".", " dot ").replace("/", " slash ")
    spoken = spoken.replace("_", " underscore ").replace("-", " dash ")
    return f"link {spoken}{suffix}"


def _spoken_code(code: str) -> str:
    replacements = (
        ("==", " equals "),
        ("!=", " not equals "),
        ("<=", " less than or equal to "),
        (">=", " greater than or equal to "),
        ("->", " returns "),
        ("=>", " implies "),
        ("+=", " plus equals "),
        ("-=", " minus equals "),
        ("&&", " and "),
        ("||", " or "),
    )
    for symbol, spoken in replacements:
        code = code.replace(symbol, spoken)
    symbols = {
        "(": " open parenthesis ",
        ")": " close parenthesis ",
        "[": " open bracket ",
        "]": " close bracket ",
        "{": " open brace ",
        "}": " close brace ",
        ":": " colon ",
        ";": " semicolon ",
        "=": " equals ",
        "+": " plus ",
        "-": " minus ",
        "*": " asterisk ",
        "/": " slash ",
        "\\": " backslash ",
        ".": " dot ",
        "_": " underscore ",
        "#": " hash ",
        "<": " less than ",
        ">": " greater than ",
        "'": " quote ",
        '"': " quote ",
        "@": " at ",
        "%": " percent ",
        "&": " ampersand ",
        "|": " pipe ",
    }
    for symbol, spoken in symbols.items():
        code = code.replace(symbol, spoken)
    return re.sub(r"\s+", " ", code.replace("\n", ". New line. ")).strip()


def _normalize_code_block(match: re.Match[str]) -> str:
    language = match.group(1).strip()
    code = match.group(2).strip()
    prefix = f"{language} code: " if language else "Code: "
    return prefix + _spoken_code(code)


def normalize_speech_text(original_text: str) -> str:
    """Convert Markdown and technical text to speech without changing the source."""
    text = re.sub(
        r"```([^\n`]*)\n(.*?)```",
        _normalize_code_block,
        original_text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda match: f"Image: {match.group(1)}",
        text,
    )
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        lambda match: f"{match.group(1)}, {_spoken_url(match.group(2))}",
        text,
    )
    text = re.sub(r"https?://[^\s<>()]+", lambda match: _spoken_url(match.group()), text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\|?[-:| ]+\|?\s*$", "", text, flags=re.MULTILINE)
    text = text.replace("|", ", ")
    text = re.sub(r"(\*\*|__)(.+?)\1", lambda match: match.group(2), text)
    text = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"(?<!\S)[*_~]{1,2}(?=\S)|(?<=\S)[*_~]{1,2}(?!\S)", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("`", "")
    text = re.sub(r"\be\.g\.\s*", "for example ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bi\.e\.\s*", "that is ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:Mr|Mister)\.\s*", "Mister ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bMrs\.\s*", "Missus ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bMs\.\s*", "Miss ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bDr\.\s*", "Doctor ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bvs\.\s*", "versus ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(?:API|CLI|CPU|GPU|HTTP|HTTPS|JSON|MCP|SQL|STT|TTS|URL|VAD)\b",
        lambda match: _ACRONYMS[match.group().upper()],
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


class SpeechTextNormalizer:
    """Buffer original chunks and emit only complete, Markdown-safe phrases."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, original_chunk: str) -> list[str]:
        self._buffer += original_chunk
        phrases: list[str] = []
        while (boundary := _sentence_boundary(self._buffer)) is not None:
            original_phrase = self._buffer[:boundary].strip()
            self._buffer = self._buffer[boundary:].lstrip()
            phrase = normalize_speech_text(original_phrase)
            if phrase:
                phrases.append(phrase)
        return phrases

    def finish(self) -> list[str]:
        remainder = self._buffer.strip()
        self._buffer = ""
        if not remainder:
            return []

        fence_start = remainder.rfind("```")
        if fence_start >= 0 and remainder.count("```") % 2:
            remainder = remainder[:fence_start].strip()
        phrase = normalize_speech_text(remainder)
        return [phrase] if phrase else []
