import re
from typing import List


class TextPreprocessor:
    """
    Preprocesses user text in a simple, explainable way.

    Steps:
    1. Lowercase text
    2. Capture punctuation signals before removal
    3. Remove punctuation
    4. Tokenize into words
    5. Append special tokens for important punctuation cues
    """

    def __init__(self) -> None:
        self.word_pattern = re.compile(r"\b\w+\b")
        self.punctuation_pattern = re.compile(r"[^\w\s]")

    def preprocess(self, text: str) -> str:
        text = "" if text is None else str(text)
        text = text.strip().lower()

        special_tokens: List[str] = []
        if "?" in text:
            special_tokens.append("__HAS_QUESTION__")
        if "!" in text:
            special_tokens.append("__HAS_EXCLAMATION__")

        cleaned_text = self.punctuation_pattern.sub(" ", text)
        tokens = self.word_pattern.findall(cleaned_text)
        tokens.extend(special_tokens)

        return " ".join(tokens)
