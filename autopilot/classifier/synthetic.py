"""Generate a synthetic labeled training set across 4 domains x 3 tiers.

Each tier is produced from templates with genuinely different structural
complexity (length, sub-requirements, nesting) so the tier label correlates
with the *features* — not with a single give-away token. This keeps the
held-out accuracy honest rather than trivially inflated.

Tiers:  simple (Tier 1) · moderate (Tier 2) · complex (Tier 3)
Domains: coding · support · summarization · general
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

TIERS = ("simple", "moderate", "complex")
DOMAINS = ("coding", "support", "summarization", "general")



_TOPICS = [
    "user authentication", "the billing module", "a CSV parser", "the search API",
    "dark mode", "the export feature", "rate limiting", "the cache layer",
    "password reset", "the dashboard", "image uploads", "the webhook handler",
]
_LANGS = ["Python", "TypeScript", "Go", "Rust", "Java", "SQL"]
_DOCS = ["the quarterly report", "this research paper", "the meeting transcript",
         "the support ticket thread", "the API changelog", "the legal contract"]

_SIMPLE = {
    "coding": [
        "How do I print a list in {lang}?",
        "What does the {lang} keyword 'return' do?",
        "Fix this typo in my {lang} variable name.",
        "How to comment a line in {lang}?",
    ],
    "support": [
        "How do I reset my password?",
        "Where is the logout button?",
        "What are your support hours?",
        "How do I change my email address?",
    ],
    "summarization": [
        "Give me a one-line summary of {doc}.",
        "What is {doc} about in a sentence?",
        "TL;DR of {doc}?",
    ],
    "general": [
        "What is the capital of France?",
        "Define photosynthesis.",
        "What day comes after Monday?",
        "Convert 10 km to miles.",
    ],
}

_MODERATE = {
    "coding": [
        "Write a {lang} function for {topic} and include basic error handling.",
        "Refactor {topic} in {lang} to be more readable and add comments.",
        "Explain how {topic} works and give a short {lang} example.",
    ],
    "support": [
        "I was charged twice this month and also my invoice shows the wrong plan. "
        "Can you help me understand what happened?",
        "My export is failing and then the page reloads. What should I try first?",
        "I need to update my billing address and also add a second user to my account.",
    ],
    "summarization": [
        "Summarize {doc} in three bullet points and note the main conclusion.",
        "Give me a paragraph summary of {doc} and list any action items.",
    ],
    "general": [
        "Explain the difference between weather and climate, with an example of each.",
        "Compare cats and dogs as pets across cost, space, and time commitment.",
        "Walk me through how to make cold brew coffee and why it tastes different.",
    ],
}

_COMPLEX = {
    "coding": [
        "Design and implement {topic} in {lang}. Handle concurrent access, add "
        "retries with backoff, write unit tests, and explain the trade-offs of your "
        "approach versus a simpler design. Then suggest how it would scale to 10x load.",
        "Refactor {topic} in {lang} to support pluggable backends, maintain backward "
        "compatibility, add type hints throughout, and document the migration path for "
        "existing callers including edge cases and rollback strategy.",
    ],
    "support": [
        "I upgraded my plan, was double-charged, then downgraded, and now two of my "
        "team members lost access while a third still has admin rights they shouldn't. "
        "I need the charges reconciled, access restored correctly per role, and an "
        "explanation of how to prevent this during future plan changes.",
    ],
    "summarization": [
        "Read {doc} in full, produce an executive summary, extract every commitment "
        "with its owner and deadline, identify contradictions or risks, and rewrite the "
        "key findings for both a technical and a non-technical audience.",
    ],
    "general": [
        "Analyze the economic and ethical arguments for and against a universal basic "
        "income, weigh the strongest objections to each side, account for second-order "
        "effects on labor markets, and conclude with the conditions under which it would "
        "most plausibly succeed or fail.",
    ],
}

_BY_TIER = {"simple": _SIMPLE, "moderate": _MODERATE, "complex": _COMPLEX}


_BOUNDARY: list[tuple[str, str, str]] = [
    
    ("Prove the halting problem is undecidable.", "complex", "general"),
    ("Derive backpropagation from first principles.", "complex", "general"),
    ("Design a distributed rate limiter.", "complex", "coding"),
    ("Refactor this for thread safety and prove correctness.", "complex", "coding"),

    ("Hi there, I hope you're having a wonderful day! I was just sitting here "
     "wondering about something fairly small and I'd love your help — could you "
     "please just tell me what time zone London is in? Thank you so much!",
     "simple", "general"),
    ("So I've been meaning to ask this for a while and kept forgetting, but here "
     "goes — what is two plus two? Appreciate it!", "simple", "general"),
    
    ("Why does my recursive function hit a stack overflow on large inputs?",
     "moderate", "coding"),
    ("Should I use a list or a set here, and why?", "moderate", "coding"),

    ("Please summarize the attached three-paragraph email from my landlord about "
     "the parking change into one short note I can forward to my roommate.",
     "moderate", "summarization"),
   
    ("Double charged and locked out.", "moderate", "support"),
]


def _boundary_rows(rng: random.Random, repeats: int) -> list[tuple[str, str, str]]:
    """Replicate boundary cases with mild variation to give them training weight."""
    out: list[tuple[str, str, str]] = []
    for _ in range(repeats):
        for prompt, tier, domain in _BOUNDARY:
            p = prompt
            if rng.random() < 0.3:
                p = p.rstrip(".!") + "."
            out.append((p, tier, domain))
    return out


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        lang=rng.choice(_LANGS),
        topic=rng.choice(_TOPICS),
        doc=rng.choice(_DOCS),
    )


def generate(per_domain_per_tier: int = 80, seed: int = 13) -> list[tuple[str, str, str]]:
    """Return list of (prompt, tier, domain) triples.

    Default 80 * 3 tiers * 4 domains = 960 labeled examples.
    Light noise (truncation / appending a clause) adds within-tier variety so
    the model can't memorize exact templates.
    """
    rng = random.Random(seed)
    rows: list[tuple[str, str, str]] = []
    for domain in DOMAINS:
        for tier in TIERS:
            templates = _BY_TIER[tier][domain]
            for _ in range(per_domain_per_tier):
                base = _fill(rng.choice(templates), rng)
                
                if rng.random() < 0.25 and tier != "complex":
                    base = base.rstrip(".?") + ", please."
                if rng.random() < 0.15 and tier == "moderate":
                    base += " Keep it concise."
                rows.append((base, tier, domain))
    rows.extend(_boundary_rows(rng, repeats=max(1, per_domain_per_tier // 8)))
    rng.shuffle(rows)
    return rows


def write_csv(path: str | Path, per_domain_per_tier: int = 80, seed: int = 13) -> int:
    """Generate and write the dataset to CSV. Returns row count."""
    rows = generate(per_domain_per_tier, seed)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "tier", "domain"])
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    n = write_csv("data/training/synthetic_v1.csv")
    print(f"Wrote {n} labeled prompts to data/training/synthetic_v1.csv")
