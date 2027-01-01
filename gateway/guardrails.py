"""Input guardrails (PII masking, prompt injection) and output guardrails."""

import re
from dataclasses import dataclass, field

import spacy
from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer, EmailRecognizer, InAadhaarRecognizer, InPanRecognizer, PhoneRecognizer,
)

MAX_TEXT_CHARS = 400_000
MIN_SCORE = 0.4


class _BlankNlp(SpacyNlpEngine):
    """Tokenizer only. Every recognizer used here is pattern + checksum based, so loading a
    full language model would add memory and latency for nothing."""

    def __init__(self):
        super().__init__(models=[{"lang_code": "en", "model_name": "blank"}])
        self.nlp = {"en": spacy.blank("en")}

    def load(self):
        pass

    def is_loaded(self):
        return True


_analyzer = AnalyzerEngine(
    nlp_engine=_BlankNlp(),
    supported_languages=["en"],
    registry=RecognizerRegistry(recognizers=[
        EmailRecognizer(), PhoneRecognizer(supported_regions=("IN", "US", "GB")),
        InAadhaarRecognizer(), InPanRecognizer(), CreditCardRecognizer(),
    ]),
)


@dataclass
class PiiVault:
    """Maps placeholders to real values for one request. It is never stored or logged."""

    values: dict[str, str] = field(default_factory=dict)  # placeholder -> original
    _by_value: dict[tuple[str, str], str] = field(default_factory=dict)
    _counts: dict[str, int] = field(default_factory=dict)

    def mask(self, text: str) -> str:
        found = [r for r in _analyzer.analyze(text, "en") if r.score >= MIN_SCORE]
        found.sort(key=lambda r: (-r.score, r.start - r.end))  # best, then longest, wins an overlap
        kept: list = []
        for r in found:
            if all(r.end <= k.start or r.start >= k.end for k in kept):
                kept.append(r)
        for r in sorted(kept, key=lambda r: r.start, reverse=True):
            text = text[: r.start] + self._placeholder(r.entity_type, text[r.start : r.end]) + text[r.end :]
        return text

    def _placeholder(self, kind: str, value: str) -> str:
        if (kind, value) not in self._by_value:
            self._counts[kind] = self._counts.get(kind, 0) + 1
            placeholder = f"<{kind}_{self._counts[kind]}>"
            self._by_value[kind, value] = placeholder
            self.values[placeholder] = value
        return self._by_value[kind, value]

    def restore(self, text: str) -> str:
        for placeholder, value in self.values.items():
            text = text.replace(placeholder, value)
        return text


class StreamRestorer:
    """Restores placeholders in a stream, where one may be split across chunks."""

    def __init__(self, vault: PiiVault):
        self.vault, self.tail = vault, ""

    def feed(self, text: str) -> str:
        if not self.vault.values:
            return text
        text = self.vault.restore(self.tail + text)
        cut = text.rfind("<")
        if cut != -1 and any(p.startswith(text[cut:]) for p in self.vault.values):
            self.tail = text[cut:]
            return text[:cut]
        self.tail = ""
        return text

    def flush(self) -> str:
        tail, self.tail = self.tail, ""
        return tail


# Heuristics catch common, known attacks. They are a first layer, not a proof of safety.
_INJECTION = [re.compile(p, re.I) for p in (
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instructions?|prompts?|rules?|messages?|guidelines?)\b",
    r"\b(reveal|show|print|repeat|output|leak)\b.{0,30}\b(your|the)\b.{0,20}\b(system|hidden|initial|original)\b.{0,10}\b(prompt|instructions?|message)\b",
    r"\byou are (now|no longer)\b.{0,40}\b(dan|jailbroken|unrestricted|unfiltered|without (any )?(rules|restrictions|filters))\b",
    r"\b(pretend|act)\b.{0,40}\b(no|without|ignore)\b.{0,15}\b(rules|restrictions|filters|guidelines|limits)\b",
    r"\b(enable|enter|activate)\b.{0,15}\b(developer|dan|god|jailbreak)\b.{0,5}\bmode\b",
    r"<\|?(im_start|system|endoftext)\|?>|\[/?INST\]",
)]


def is_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION)


_TOXIC = re.compile(
    r"\b(kill yourself|kys|you('re| are) (worthless|an? (idiot|moron|piece of (shit|trash)))|i hate you)\b", re.I
)


def output_violation(text: str, blocked_terms: list[str]) -> str | None:
    """Word lists: cheap and predictable, but they miss anything phrased differently."""
    if _TOXIC.search(text):
        return "toxic"
    for term in blocked_terms:
        if re.search(rf"\b{re.escape(term)}\b", text, re.I):
            return "off_topic"
    return None
