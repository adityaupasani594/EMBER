"""Small mixed-difficulty QA benchmark bundled with EMBER."""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.types import StageID


@dataclass(frozen=True)
class QAExample:
    query_id: str
    question: str
    gold_answer: str
    aliases: tuple[str, ...]
    difficulty: str
    expected_stage: StageID
    domain: str


@dataclass(frozen=True)
class MixedQABenchmark:
    name: str
    description: str
    examples: tuple[QAExample, ...]


_LARGE_EXAMPLES = None

def _generate_large_benchmark() -> tuple[QAExample, ...]:
    from src._shared import knowledge_facts
    facts = knowledge_facts()
    examples = []
    
    # Base templates mapped by domain
    base_templates = {
        "general": [
            "Can you tell me what is the {pattern}?",
            "What is the {pattern}?",
            "Explain the {pattern} simply.",
            "Could you explain the details of the {pattern}?",
            "What is the {pattern} in general?",
            "Please retrieve information about the {pattern}.",
            "Provide a comprehensive analysis of the {pattern}.",
            "Explain the {pattern} in depth and trace its context.",
            "Write a detailed explanation of the {pattern} for a specialist.",
        ],
        "code": [
            "What does {pattern} do?",
            "Show a simple code snippet for {pattern}.",
            "Explain {pattern} in python.",
            "How do I implement {pattern} in python?",
            "What is the purpose of {pattern}?",
            "Could you explain how to debug {pattern}?",
            "Perform a thorough debugging of {pattern} in a complex application.",
            "Optimize a python function that utilizes {pattern}.",
            "Provide an expert synthesis on the efficiency of {pattern}.",
        ],
        "math": [
            "What is {pattern}?",
            "Give the formula for {pattern}.",
            "Calculate {pattern} simply.",
            "Derive the relation for {pattern}.",
            "Explain the geometry or algebra of {pattern}.",
            "What are the boundary conditions for {pattern}?",
            "Prove the mathematical theory behind {pattern}.",
            "Solve a complex system of equations using {pattern}.",
            "Provide an expert algebraic analysis of {pattern}.",
        ],
        "physics": [
            "What is the physical meaning of {pattern}?",
            "Define {pattern} in physics.",
            "What is {pattern} at sea level?",
            "How does {pattern} relate to energy transfer?",
            "Explain {pattern} in thermodynamics.",
            "Describe the physical constraints of {pattern}.",
            "Formulate the schrodinger equation or conservation laws for {pattern}.",
            "Calculate the heat or motion change using {pattern}.",
            "Provide a deep physical proof for {pattern}.",
        ],
        "reasoning": [
            "Solve this simple logic query: {pattern}.",
            "What is the conclusion of {pattern}?",
            "Explain {pattern} logically.",
            "Verify this logical deduction: {pattern}.",
            "Analyze the syllogism or transitive relation in {pattern}.",
            "Reason step-by-step about {pattern}.",
            "Evaluate the cognitive bias or complex logic puzzle in {pattern}.",
            "Construct a formal deduction proof for {pattern}.",
            "Analyze the transitive logic and sequence of {pattern}.",
        ]
    }
    
    # Programmatically expand to 45 templates per domain (15 easy, 15 medium, 15 hard)
    templates = {}
    for domain, base_list in base_templates.items():
        domain_templates = []
        # 15 easy templates
        for base in base_list[0:3]:
            for var in [
                "{base}",
                "Briefly, {base}",
                "Quick question: {base}",
                "In one sentence, {base}",
                "Tell me quickly, {base}",
            ]:
                domain_templates.append(var.format(base=base))
        # 15 medium templates
        for base in base_list[3:6]:
            for var in [
                "{base}",
                "Using standard knowledge, {base}",
                "With intermediate detail, {base}",
                "Can you explain in detail: {base}",
                "Provide a clear explanation for: {base}",
            ]:
                domain_templates.append(var.format(base=base))
        # 15 hard templates
        for base in base_list[6:9]:
            for var in [
                "{base}",
                "Using deep expert knowledge, {base}",
                "For an advanced scholar: {base}",
                "Conduct a rigorous, deep-dive analysis on: {base}",
                "Provide an exhaustive and highly technical report on: {base}",
            ]:
                domain_templates.append(var.format(base=base))
        templates[domain] = domain_templates
    
    templates["retrieval"] = templates["general"]
    
    # 45 configs corresponding to templates
    configs = []
    # 15 easy
    for i in range(10):
        configs.append(("easy", StageID.REFLEX))
    for i in range(5):
        configs.append(("easy", StageID.KNOWLEDGE))
    # 15 medium
    for i in range(5):
        configs.append(("medium", StageID.KNOWLEDGE))
    for i in range(10):
        configs.append(("medium", StageID.REASONING))
    # 15 hard
    for i in range(5):
        configs.append(("hard", StageID.DEEP_REASON))
    for i in range(10):
        configs.append(("hard", StageID.EXPERT_SELECT))
        
    for fact_idx, fact in enumerate(facts):
        domain = fact.domain
        t_list = templates.get(domain, templates["general"])
        
        for t_idx, (difficulty, expected_stage) in enumerate(configs):
            q_text = t_list[t_idx].format(pattern=fact.pattern)
            query_id = f"{domain}-{fact_idx:02d}-{t_idx:02d}"
            examples.append(
                QAExample(
                    query_id=query_id,
                    question=q_text,
                    gold_answer=fact.answer,
                    aliases=fact.aliases,
                    difficulty=difficulty,
                    expected_stage=expected_stage,
                    domain=domain,
                )
            )
            
    return tuple(examples)


def load_mixed_difficulty_benchmark() -> MixedQABenchmark:
    global _LARGE_EXAMPLES
    if _LARGE_EXAMPLES is None:
        _LARGE_EXAMPLES = _generate_large_benchmark()
    return MixedQABenchmark(
        name="ember_mixed_qa_small",
        description=(
            "Large mixed-difficulty QA benchmark containing 1100+ examples across domains "
            "for paper-quality adaptive routing evaluation."
        ),
        examples=_LARGE_EXAMPLES,
    )


def split_mixed_difficulty_benchmark(
    benchmark: MixedQABenchmark,
    *,
    validation_fraction: float = 0.40,
    seed: int = 0,
) -> tuple[tuple[QAExample, ...], tuple[QAExample, ...]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1).")
    examples = list(benchmark.examples)
    rng = random.Random(seed)
    rng.shuffle(examples)
    split_index = max(1, min(len(examples) - 1, int(round(len(examples) * validation_fraction))))
    validation_examples = tuple(examples[:split_index])
    evaluation_examples = tuple(examples[split_index:])
    return validation_examples, evaluation_examples


__all__ = ["QAExample", "MixedQABenchmark", "load_mixed_difficulty_benchmark", "split_mixed_difficulty_benchmark"]
