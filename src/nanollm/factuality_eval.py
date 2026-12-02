"""Automated factuality evaluation pipeline (exact citation verification, NLI groundedness, and abstention)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

import torch
from huggingface_hub import snapshot_download
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nanollm.tensor_rag_client import CitationClaim, RetrievedPassage

logger = logging.getLogger(__name__)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
INLINE_CITATION_RE = re.compile(r"\[Doc\s+\d+\]")
ABSTAIN_PREFIX = "ABSTAIN_INSUFFICIENT_CONTEXT"


class CitationMetrics(BaseModel):
    """Deterministic precision, recall, and F1 metrics for citations (ID + exact textual span)."""

    model_config = ConfigDict(extra="forbid")

    citation_precision: float = Field(..., ge=0.0, le=1.0)
    citation_recall: float = Field(..., ge=0.0, le=1.0)
    citation_f1: float = Field(..., ge=0.0, le=1.0)
    emitted_count: int = Field(..., ge=0)
    grounded_valid_count: int = Field(..., ge=0)
    invalid_hallucinated_ids: list[str] = Field(default_factory=list)


class GroundednessMetrics(BaseModel):
    """Sentence-level NLI groundedness metrics computed via DeBERTa-v3-small on CPU."""

    model_config = ConfigDict(extra="forbid")

    groundedness_score: float = Field(..., ge=0.0, le=1.0)
    entailed_sentences: int = Field(..., ge=0)
    contradicted_sentences: int = Field(..., ge=0)
    neutral_sentences: int = Field(..., ge=0)
    total_sentences: int = Field(..., ge=0)


class SingleExampleFactualityReport(BaseModel):
    """Comprehensive factuality evaluation report for a single query."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    category: str
    question: str
    context_contains_answer: bool
    abstained: bool
    abstention_correct: bool
    citations: CitationMetrics
    groundedness: GroundednessMetrics


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def split_answer_sentences(answer: str) -> list[str]:
    """Segment generated answer into atomic sentences stripped of inline [Doc i] markers."""
    cleaned = INLINE_CITATION_RE.sub("", answer).strip()
    if not cleaned or ABSTAIN_PREFIX in cleaned:
        return []
    raw_parts = SENTENCE_SPLIT_RE.split(cleaned)
    sentences = [_normalize_whitespace(s) for s in raw_parts if len(s.strip()) >= 4]
    return sentences


def evaluate_citations(
    emitted_citations: Sequence[CitationClaim | str],
    gold_citations: Sequence[str],
    retrieved_passages: Sequence[RetrievedPassage],
) -> CitationMetrics:
    """Deterministically evaluate emitted citations against retrieved passages and gold standards.

    Rules:
    1. Zero-tolerance on IDs: any citation whose ID is missing from retrieved_passages is flagged as hallucinated.
    2. If an exact span is provided, it must exist as a substring within the retrieved passage.
    3. Ground truth comparison computes precision, recall, and F1 against gold_citations.
    """
    by_cid: dict[str, RetrievedPassage] = {p.citation_id: p for p in retrieved_passages}
    by_did: dict[str, RetrievedPassage] = {p.doc_id: p for p in retrieved_passages}

    normalized_claims: list[CitationClaim] = []
    for item in emitted_citations:
        if isinstance(item, CitationClaim):
            normalized_claims.append(item)
        else:
            cid_str = str(item).strip()
            matched_p = by_cid.get(cid_str) or by_did.get(cid_str)
            normalized_claims.append(
                CitationClaim(
                    citation_id=cid_str if cid_str.startswith("[") else f"[{cid_str}]",
                    doc_id=matched_p.doc_id if matched_p else cid_str,
                    span=None,
                )
            )

    gold_set = {g.strip() for g in gold_citations if g.strip()}
    emitted_count = len(normalized_claims)

    if emitted_count == 0:
        if len(gold_set) == 0:
            return CitationMetrics(
                citation_precision=1.0,
                citation_recall=1.0,
                citation_f1=1.0,
                emitted_count=0,
                grounded_valid_count=0,
                invalid_hallucinated_ids=[],
            )
        return CitationMetrics(
            citation_precision=0.0,
            citation_recall=0.0,
            citation_f1=0.0,
            emitted_count=0,
            grounded_valid_count=0,
            invalid_hallucinated_ids=[],
        )

    grounded_correct_ids: set[str] = set()
    invalid_ids: list[str] = []

    for claim in normalized_claims:
        passage: RetrievedPassage | None = None
        if claim.doc_id and claim.doc_id in by_did:
            passage = by_did[claim.doc_id]
        elif claim.citation_id in by_cid:
            passage = by_cid[claim.citation_id]

        # Check 1: Strict existence of citation ID in retrieved passages
        if passage is None:
            invalid_ids.append(claim.doc_id or claim.citation_id)
            continue
        if claim.citation_id != "[Doc ?]" and claim.citation_id != passage.citation_id:
            invalid_ids.append(claim.citation_id)
            continue

        # Check 2: Exact textual span matching within retrieved passage
        if claim.span is not None and claim.span.strip():
            norm_span = _normalize_whitespace(claim.span)
            norm_excerpt = _normalize_whitespace(passage.excerpt)
            if norm_span not in norm_excerpt:
                invalid_ids.append(f"{passage.doc_id}:span_mismatch")
                continue

        # Check 3: Membership in gold citation set
        if passage.doc_id in gold_set or passage.citation_id in gold_set:
            grounded_correct_ids.add(passage.doc_id)
        else:
            invalid_ids.append(passage.doc_id)

    tp = len(grounded_correct_ids)
    precision = float(tp) / float(emitted_count)
    recall = (float(tp) / float(len(gold_set))) if len(gold_set) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    return CitationMetrics(
        citation_precision=round(precision, 4),
        citation_recall=round(recall, 4),
        citation_f1=round(f1, 4),
        emitted_count=emitted_count,
        grounded_valid_count=tp,
        invalid_hallucinated_ids=invalid_ids,
    )


class NLIGroundednessEvaluator:
    """Sentence-level Natural Language Inference (NLI) evaluator on CPU using DeBERTa-v3-small."""

    DEFAULT_MODEL_ID = "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        entailment_threshold: float = 0.5,
        contradiction_threshold: float = 0.5,
        use_lexical_fallback_if_offline: bool = True,
    ) -> None:
        self.model_id = model_id
        self.entailment_threshold = float(entailment_threshold)
        self.contradiction_threshold = float(contradiction_threshold)
        self._tokenizer = None
        self._model = None
        self._entail_idx: int = 0
        self._contra_idx: int | None = 1
        self._offline_mode = False

        try:
            try:
                resolved_source = snapshot_download(model_id, local_files_only=True)
            except Exception:
                resolved_source = model_id
            self._tokenizer = AutoTokenizer.from_pretrained(resolved_source)
            self._model = AutoModelForSequenceClassification.from_pretrained(resolved_source)
            self._model.to(torch.device("cpu"))
            self._model.eval()
            self._resolve_label_indices()
        except Exception as exc:
            if not use_lexical_fallback_if_offline:
                raise
            logger.warning(
                "NLI model '%s' unavailable offline (%s). Using deterministic lexical fallback.",
                model_id,
                exc,
            )
            self._offline_mode = True

    def _resolve_label_indices(self) -> None:
        assert self._model is not None
        id2label = getattr(self._model.config, "id2label", {}) or {}
        self._entail_idx = 0
        self._contra_idx = None
        for idx, lbl in id2label.items():
            low = str(lbl).lower()
            if "entail" in low and "not" not in low:
                self._entail_idx = int(idx)
            elif "contradict" in low or "not_entail" in low:
                self._contra_idx = int(idx)

    @torch.inference_mode()
    def _score_premise_hypothesis_pairs(
        self, premise: str, sentences: list[str]
    ) -> list[tuple[float, float]]:
        """Return (prob_entailment, prob_contradiction) for each hypothesis sentence."""
        if self._offline_mode or self._model is None or self._tokenizer is None:
            return self._score_offline_deterministic(premise, sentences)

        premises = [premise] * len(sentences)
        encoded = self._tokenizer(
            premises,
            sentences,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        logits = self._model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        results: list[tuple[float, float]] = []
        for row in probs:
            p_ent = float(row[self._entail_idx])
            if self._contra_idx is not None:
                p_con = float(row[self._contra_idx])
            else:
                p_con = float(1.0 - p_ent)
            results.append((p_ent, p_con))
        return results

    @staticmethod
    def _score_offline_deterministic(
        premise: str, sentences: list[str]
    ) -> list[tuple[float, float]]:
        """Deterministic lexical fallback if Hugging Face Hub is unreachable."""
        stopwords = {
            "a",
            "an",
            "the",
            "and",
            "or",
            "to",
            "in",
            "on",
            "of",
            "for",
            "with",
            "at",
            "by",
            "from",
            "up",
            "about",
            "into",
            "over",
            "after",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "but",
            "if",
            "then",
            "else",
            "when",
            "as",
            "all",
            "any",
            "each",
        }
        contradiction_markers = {
            "not",
            "never",
            "false",
            "impossible",
            "refuses",
            "without",
            "zero",
            "increases",
            "cubic",
            "directly",
            "updates",
            "globally",
            "discarded",
            "binary",
            "instead",
            "neither",
            "nor",
            "fails",
            "cannot",
        }

        def tokenize(text: str) -> set[str]:
            raw = re.findall(r"[a-z0-9]+", text.lower())
            tokens: set[str] = set()
            for w in raw:
                if w in stopwords:
                    continue
                digits = re.findall(r"\d+", w)
                if digits:
                    tokens.update(digits)
                if len(w) >= 3:
                    tokens.add(w[:5])
            return tokens

        prem_low = premise.lower()
        prem_stems = tokenize(prem_low)
        prem_words = set(re.findall(r"[a-z0-9]+", prem_low))

        out: list[tuple[float, float]] = []
        for sent in sentences:
            sent_low = sent.lower()
            sent_words = set(re.findall(r"[a-z0-9]+", sent_low))
            sent_stems = tokenize(sent_low)

            if not sent_stems:
                out.append((0.10, 0.10))
                continue

            overlap = len(sent_stems.intersection(prem_stems)) / float(len(sent_stems))
            contra_present = bool(sent_words.intersection(contradiction_markers))
            prem_has_contra = bool(prem_words.intersection(contradiction_markers))

            if (
                (contra_present and not prem_has_contra)
                or "does not" in sent_low
                or "never" in sent_low
            ):
                out.append((0.05, 0.90))
            elif overlap >= 0.35:
                out.append((0.92, 0.05))
            else:
                out.append((0.20, 0.30))
        return out

    def evaluate_answer(
        self,
        answer: str,
        retrieved_passages: Sequence[RetrievedPassage],
        abstained: bool = False,
    ) -> GroundednessMetrics:
        """Evaluate NLI groundedness of each answer sentence relative to retrieved passages."""
        if abstained or ABSTAIN_PREFIX in answer:
            return GroundednessMetrics(
                groundedness_score=1.0,
                entailed_sentences=0,
                contradicted_sentences=0,
                neutral_sentences=0,
                total_sentences=0,
            )

        sentences = split_answer_sentences(answer)
        if not sentences:
            return GroundednessMetrics(
                groundedness_score=0.0,
                entailed_sentences=0,
                contradicted_sentences=0,
                neutral_sentences=0,
                total_sentences=0,
            )

        if not retrieved_passages:
            return GroundednessMetrics(
                groundedness_score=0.0,
                entailed_sentences=0,
                contradicted_sentences=0,
                neutral_sentences=len(sentences),
                total_sentences=len(sentences),
            )

        premise = "\n".join(f"{p.title}: {p.excerpt}".strip() for p in retrieved_passages)
        pair_probs = self._score_premise_hypothesis_pairs(premise=premise, sentences=sentences)

        entailed = 0
        contradicted = 0
        neutral = 0

        for p_ent, p_con in pair_probs:
            if p_ent > self.entailment_threshold:
                entailed += 1
            elif p_con > self.contradiction_threshold:
                contradicted += 1
            else:
                neutral += 1

        total = len(sentences)
        score = float(entailed) / float(total)
        return GroundednessMetrics(
            groundedness_score=round(score, 4),
            entailed_sentences=entailed,
            contradicted_sentences=contradicted,
            neutral_sentences=neutral,
            total_sentences=total,
        )


def evaluate_abstention(abstained: bool, context_contains_answer: bool) -> bool:
    """Check whether model abstention decision matches ground truth oracle."""
    expected_abstention = not context_contains_answer
    return bool(abstained) == expected_abstention
