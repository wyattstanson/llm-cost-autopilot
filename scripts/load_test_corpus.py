"""Load test corpus — a balanced set of 60 prompts.

20 prompts per tier across 4 domains (coding, support, summarization, general).
Designed to exercise the classifier's full decision space and surface routing
behaviour you can't see with synthetic data alone.

Used by scripts/load_test.py. Keep this file plain Python (not JSON) so it's
diff-readable and easy to extend.
"""
from __future__ import annotations

CORPUS: list[tuple[str, str, str]] = [
    
    ("What is the capital of France?", "general", "simple"),
    ("How do I reset my password?", "support", "simple"),
    ("What time is it in Tokyo?", "general", "simple"),
    ("Translate 'hello' to Spanish.", "general", "simple"),
    ("Print 'Hello World' in Python.", "coding", "simple"),
    ("How do I uninstall an app on iPhone?", "support", "simple"),
    ("Summarize: The cat sat on the mat. The mat was red.", "summarization", "simple"),
    ("What is 25 times 4?", "general", "simple"),
    ("Where is the nearest ATM?", "support", "simple"),
    ("List three primary colors.", "general", "simple"),
    ("Define photosynthesis briefly.", "general", "simple"),
    ("What year did WW2 end?", "general", "simple"),
    ("Convert 100 USD to EUR.", "general", "simple"),
    ("How to take a screenshot on Mac?", "support", "simple"),
    ("Reverse the string 'hello'.", "coding", "simple"),
    ("Summarize: 'It was raining. We stayed home.'", "summarization", "simple"),
    ("What is HTTP?", "general", "simple"),
    ("Cancel my subscription.", "support", "simple"),
    ("What's 2 + 2?", "general", "simple"),
    ("Convert Celsius to Fahrenheit: 30C", "general", "simple"),

    ("Write a Python function to parse a CSV file with proper error handling.",
     "coding", "moderate"),
    ("Explain the difference between SQL JOIN types with examples.",
     "general", "moderate"),
    ("Summarize the key arguments of a 2000-word essay on remote work.",
     "summarization", "moderate"),
    ("My app crashes on startup after the latest update. What should I check?",
     "support", "moderate"),
    ("Implement a binary search algorithm in JavaScript with comments.",
     "coding", "moderate"),
    ("Compare React, Vue, and Angular for a small startup.",
     "general", "moderate"),
    ("How do I configure SSL on an nginx reverse proxy?",
     "support", "moderate"),
    ("Summarize this product review into pros and cons (5 points each).",
     "summarization", "moderate"),
    ("Write a regex to validate international phone numbers.",
     "coding", "moderate"),
    ("Explain Big-O notation with three common examples.",
     "general", "moderate"),
    ("Debug: my Python script returns None instead of the list. What's wrong?",
     "support", "moderate"),
    ("Refactor this for-loop into a list comprehension and explain.",
     "coding", "moderate"),
    ("Compare REST and GraphQL for a mobile-first API.",
     "general", "moderate"),
    ("Summarize quarterly earnings: revenue +15%, costs +8%, hiring frozen.",
     "summarization", "moderate"),
    ("How can I improve the performance of my SQL query that takes 12 seconds?",
     "support", "moderate"),
    ("Write a unit test for a function that fetches data from an API.",
     "coding", "moderate"),
    ("Explain OAuth2 to a junior developer.",
     "general", "moderate"),
    ("Outline a one-week project plan for a new dashboard feature.",
     "summarization", "moderate"),
    ("My website is loading slowly. Walk me through diagnostics.",
     "support", "moderate"),
    ("Design a database schema for a blog with comments and tags.",
     "coding", "moderate"),


    ("Design a distributed rate limiter that handles 100k requests/sec across "
     "multiple regions. Discuss consistency trade-offs, failure modes, and how "
     "you'd test it.",
     "coding", "complex"),
    ("Refactor this 200-line monolithic class into a SOLID architecture with "
     "dependency injection, write unit tests for each new class, and explain "
     "every design decision.",
     "coding", "complex"),
    ("Analyse the strategic implications of OpenAI's pricing changes on the "
     "competitive landscape for foundation model providers over the next 24 "
     "months. Consider Anthropic, Google, and open-weight providers.",
     "general", "complex"),
    ("Synthesise three conflicting research papers on remote work productivity "
     "into a balanced policy memo for a CEO, identifying methodological gaps.",
     "summarization", "complex"),
    ("My Kubernetes cluster has intermittent pod evictions, OOMKilled events, "
     "and DNS lookup failures only at peak load. Walk through diagnosis and "
     "mitigation across compute, network, and observability.",
     "support", "complex"),
    ("Implement a thread-safe LRU cache in Go with O(1) operations, support "
     "for TTL expiry, and an eviction callback. Provide benchmarks and "
     "concurrency tests.",
     "coding", "complex"),
    ("Design the data and ML architecture for a real-time fraud detection "
     "system processing 1M events/sec with sub-100ms latency. Discuss "
     "feature engineering, model serving, and feedback loops.",
     "coding", "complex"),
    ("Compare the architectural choices behind Postgres, MySQL, and CockroachDB "
     "for a global multi-tenant SaaS with strict consistency requirements.",
     "general", "complex"),
    ("Audit this codebase summary and identify the top five technical-debt "
     "items with estimated remediation cost and business impact.",
     "summarization", "complex"),
    ("My ML model's accuracy dropped 8% in production but offline metrics are "
     "stable. Walk through a full investigation including data drift, "
     "concept drift, label noise, and serving issues.",
     "support", "complex"),
    ("Architect a self-improving LLM routing system that classifies prompt "
     "complexity, routes to cheapest acceptable model, and verifies output "
     "quality with a feedback loop. (Yes — describe THIS project.)",
     "coding", "complex"),
    ("Write a formal proof that the algorithm in this paper has O(n log n) "
     "worst-case complexity, then suggest two optimisations and analyse them.",
     "coding", "complex"),
    ("Summarise five years of climate policy literature into a 500-word brief "
     "for a finance minister, with three actionable recommendations.",
     "summarization", "complex"),
    ("Design a payment reconciliation system handling 50M txns/day across 12 "
     "currencies with strict audit, idempotency, and rollback guarantees.",
     "coding", "complex"),
    ("Explain quantum entanglement to (a) a physicist, (b) a teenager, and "
     "(c) a sceptical journalist — keeping all three explanations technically "
     "accurate.",
     "general", "complex"),
    ("My distributed system has tail latency spikes every Tuesday at 03:14 UTC. "
     "Walk through a systematic investigation including infra, deployments, "
     "scheduled jobs, and external dependencies.",
     "support", "complex"),
    ("Design an A/B testing framework that handles concurrent experiments, "
     "interference effects, and provides power analysis automatically.",
     "coding", "complex"),
    ("Synthesise the contradictory evidence on minimum wage employment effects "
     "into a methodologically honest summary for a policy committee.",
     "summarization", "complex"),
    ("Critically analyse the trade-offs between event-sourcing and CRUD for a "
     "fintech ledger, including operational, regulatory, and team-cost factors.",
     "general", "complex"),
    ("My production database has 40% CPU but query latency P99 doubled. "
     "Diagnose without taking the DB offline.",
     "support", "complex"),
]


def by_tier(tier: str) -> list[str]:
    """Return all prompts with the given expected-tier hint."""
    return [p for p, _, t in CORPUS if t == tier]


def all_prompts() -> list[str]:
    return [p for p, _, _ in CORPUS]
