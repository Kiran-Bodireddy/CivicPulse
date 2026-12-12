"""Metadata-filtered hybrid retriever over Indian statutory sections."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from civicpulse.config import LEGACY_RENT_STATES
from civicpulse.schemas import StatuteSection
from civicpulse.statutes.seed_corpus import load_statutes


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


class StatuteRetriever:
    """Retrieves relevant Indian statutory sections with strict jurisdiction filtering."""

    def __init__(self, statutes: list[StatuteSection] | None = None) -> None:
        self.statutes: list[StatuteSection] = statutes or load_statutes()
        corpus_texts = [
            f"{s.act} Section {s.section} {s.title}. {s.text} {' '.join(s.keywords)}"
            for s in self.statutes
        ]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(corpus_texts)

    def _is_allowed_for_context(
        self,
        statute: StatuteSection,
        domain: str,
        detected_state: str | None,
    ) -> bool:
        if domain not in ("mixed", "general") and domain not in statute.domains:
            if "general" not in statute.domains:
                return False

        if statute.jurisdiction == "Central":
            return True

        if statute.jurisdiction == "Central-Model":
            # Critical reliability guard: do NOT cite MTA 2021 as binding law in legacy-act states
            if detected_state and detected_state.lower() in LEGACY_RENT_STATES:
                return False
            return True

        if statute.jurisdiction == "State":
            return (
                detected_state is not None
                and statute.state is not None
                and statute.state.lower() == detected_state.lower()
            )
        return False

    def retrieve(
        self,
        query: str,
        domain: str = "general",
        detected_state: str | None = None,
        top_k: int = 4,
    ) -> list[StatuteSection]:
        """Return top-k relevant statutes filtered by domain and state jurisdiction."""
        if not self.statutes:
            return []

        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix).flatten()
        q_tokens = _tokenize(query)

        q_lower = query.lower()
        scored: list[tuple[float, StatuteSection]] = []
        for idx, statute in enumerate(self.statutes):
            if not self._is_allowed_for_context(statute, domain, detected_state):
                continue

            kw_tokens = _tokenize(" ".join(statute.keywords) + " " + statute.title)
            overlap = len(q_tokens & kw_tokens)
            phrase_hits = sum(1 for kw in statute.keywords if kw.lower() in q_lower)
            domain_bonus = (
                0.06
                if domain not in ("mixed", "general")
                and domain in statute.domains
                and "general" not in statute.domains
                else 0.0
            )
            score = float(sims[idx]) + 0.08 * overlap + 0.12 * phrase_hits + domain_bonus
            if score > 0.02:
                scored.append((score, statute))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [sec for _, sec in scored[:top_k]]
