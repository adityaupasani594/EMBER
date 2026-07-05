"""Internal shared helpers for lightweight routing heuristics."""

from __future__ import annotations

from dataclasses import dataclass
import re
from hashlib import sha1

from src.types import StageID

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_PHYSICS_KEYWORDS = {
    "physics",
    "energy",
    "force",
    "heat",
    "motion",
    "wave",
    "quantum",
    "entropy",
}
_MATH_KEYWORDS = {
    "math",
    "algebra",
    "equation",
    "geometry",
    "proof",
    "integral",
    "derivative",
    "probability",
}
_CODE_KEYWORDS = {
    "code",
    "python",
    "debug",
    "compile",
    "error",
    "function",
    "class",
    "api",
}
_REASONING_KEYWORDS = {
    "reason",
    "logic",
    "deduce",
    "conclude",
    "infer",
    "step-by-step",
    "sequence",
    "puzzle",
    "puzzles",
    "logical",
    "reasoning",
}


@dataclass(frozen=True)
class KnowledgeFact:
    pattern: str
    answer: str
    aliases: tuple[str, ...]
    difficulty_rank: int
    domain: str


_KNOWLEDGE_FACTS: tuple[KnowledgeFact, ...] = (
    # Rank 1: General Capitals (17 facts)
    KnowledgeFact(pattern="capital of france", answer="Paris", aliases=("paris",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of japan", answer="Tokyo", aliases=("tokyo",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of germany", answer="Berlin", aliases=("berlin",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of italy", answer="Rome", aliases=("rome",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of spain", answer="Madrid", aliases=("madrid",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of the uk", answer="London", aliases=("london",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of the usa", answer="Washington", aliases=("washington",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of canada", answer="Ottawa", aliases=("ottawa",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of china", answer="Beijing", aliases=("beijing",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of india", answer="New Delhi", aliases=("new delhi",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of australia", answer="Canberra", aliases=("canberra",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of brazil", answer="Brasilia", aliases=("brasilia",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of russia", answer="Moscow", aliases=("moscow",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of egypt", answer="Cairo", aliases=("cairo",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of south africa", answer="Pretoria", aliases=("pretoria",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of mexico", answer="Mexico City", aliases=("mexico city",), difficulty_rank=1, domain="general"),
    KnowledgeFact(pattern="capital of argentina", answer="Buenos Aires", aliases=("buenos aires",), difficulty_rank=1, domain="general"),
    # Rank 1: Basic Math (8 facts)
    KnowledgeFact(pattern="two plus two", answer="4", aliases=("four", "4"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="one plus one", answer="2", aliases=("two", "2"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="three plus three", answer="6", aliases=("six", "6"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="five plus five", answer="10", aliases=("ten", "10"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="ten plus ten", answer="20", aliases=("twenty", "20"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="four plus four", answer="8", aliases=("eight", "8"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="two times two", answer="4", aliases=("four", "4"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="three times two", answer="6", aliases=("six", "6"), difficulty_rank=1, domain="math"),
    # Rank 1: Physics / Science (6 facts)
    KnowledgeFact(pattern="boiling point of water", answer="100 degrees celsius", aliases=("100 c", "100°c", "100 celsius"), difficulty_rank=1, domain="physics"),
    KnowledgeFact(pattern="gravity constant", answer="gravitational acceleration on Earth is approximately 9.8 meters per second squared", aliases=("9.8 meters", "second squared"), difficulty_rank=1, domain="physics"),
    KnowledgeFact(pattern="newton first law", answer="an object remains at rest or in uniform motion unless acted upon by a force", aliases=("uniform motion", "acted upon by a force"), difficulty_rank=1, domain="physics"),
    KnowledgeFact(pattern="freezing point of water", answer="0 degrees celsius", aliases=("0 c", "0°c", "0 celsius"), difficulty_rank=1, domain="physics"),
    KnowledgeFact(pattern="pythagorean theorem", answer="the square of the hypotenuse is equal to the sum of the squares of the other two sides", aliases=("square of the hypotenuse", "other two sides"), difficulty_rank=1, domain="math"),
    KnowledgeFact(pattern="prime number", answer="a prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself", aliases=("greater than 1", "positive divisors"), difficulty_rank=1, domain="math"),
    # Rank 1: Reasoning (3 facts)
    KnowledgeFact(pattern="transitive relation", answer="if a relates to b, and b relates to c, then a relates to c", aliases=("relates to b", "relates to c"), difficulty_rank=1, domain="reasoning"),
    KnowledgeFact(pattern="identity relation", answer="every element relates to itself", aliases=("relates to itself",), difficulty_rank=1, domain="reasoning"),
    KnowledgeFact(pattern="reflexive relation", answer="reflexive means relates to itself", aliases=("relates to itself",), difficulty_rank=1, domain="reasoning"),
    # Rank 2: Retrieval (Code & Science, 20 facts)
    KnowledgeFact(pattern="list append", answer="append adds an item to the end of a list", aliases=("adds an item to the end", "append adds"), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="list pop", answer="pop removes and returns an item", aliases=("removes and returns",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="dict keys", answer="keys returns list of dictionary keys", aliases=("dictionary keys",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="string split", answer="split breaks a string into a list", aliases=("breaks a string",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="array length", answer="length returns element count", aliases=("element count",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="database index", answer="a database index speeds up data retrieval operations at the cost of additional writes", aliases=("speeds up data retrieval", "additional writes"), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="binary search", answer="binary search runs in O(log n) time complexity", aliases=("log n", "time complexity"), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="quicksort complexity", answer="quicksort has O(n log n) average time complexity", aliases=("n log n", "average time"), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="bubble sort", answer="bubble sort runs in O(n^2) worst case complexity", aliases=("n^2", "worst case"), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="merge sort", answer="merge sort runs in O(n log n) complexity", aliases=("n log n",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="photosynthesis", answer="photosynthesis converts light energy into chemical energy", aliases=("light energy into chemical energy",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="respiration", answer="respiration releases energy from glucose", aliases=("releases energy",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="cell wall", answer="cell wall provides structure to plant cells", aliases=("plant cells",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="mitochondria", answer="mitochondria is the powerhouse of the cell", aliases=("powerhouse",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="gravity definition", answer="gravity pulls objects toward each other", aliases=("pulls objects",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="mass definition", answer="mass measures the amount of matter", aliases=("amount of matter",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="density definition", answer="density is mass per unit volume", aliases=("mass per unit volume",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="pressure definition", answer="pressure is force per unit area", aliases=("force per unit area",), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="speed of light", answer="the speed of light in a vacuum is approximately 299,792 kilometers per second", aliases=("299,792", "kilometers per second"), difficulty_rank=2, domain="retrieval"),
    KnowledgeFact(pattern="syllogism", answer="a syllogism is a form of reasoning where a conclusion is drawn from two premises", aliases=("drawn from two premises", "form of reasoning"), difficulty_rank=2, domain="retrieval"),
    # Rank 3: Reasoning (4 facts)
    KnowledgeFact(pattern="bayes theorem", answer="posterior is proportional to likelihood times prior", aliases=("likelihood times prior", "posterior proportional to likelihood"), difficulty_rank=3, domain="reasoning"),
    KnowledgeFact(pattern="entropy", answer="entropy is a measure of energy dispersal and disorder", aliases=("energy dispersal", "measure of disorder"), difficulty_rank=3, domain="reasoning"),
    KnowledgeFact(pattern="derivative of x squared", answer="2x", aliases=("2 x", "two x"), difficulty_rank=3, domain="reasoning"),
    KnowledgeFact(pattern="modus ponens", answer="if P implies Q, and P is true, then Q must be true", aliases=("P implies Q", "Q must be true"), difficulty_rank=3, domain="reasoning"),
    # Rank 4: Deep Reasoning / PINNs (1 fact)
    KnowledgeFact(pattern="schrodinger equation", answer="the schrodinger equation describes how the quantum state of a physical system changes with time", aliases=("quantum state", "changes with time"), difficulty_rank=4, domain="physics"),
    # Rank 5: Expert Select (1 fact)
    KnowledgeFact(pattern="quicksort implementation", answer="implementing quicksort requires expert recursive partitioning logic", aliases=("recursive partitioning", "expert recursive"), difficulty_rank=5, domain="code"),
)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def lexical_overlap(left: str, right: str) -> float:
    left_tokens = token_set(left)
    right_tokens = token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def infer_domain(text: str) -> str:
    tokens = token_set(text)
    if any(token in tokens for token in {"retrieve", "search", "lookup", "fact"}):
        return "retrieval"
    if tokens & _PHYSICS_KEYWORDS:
        return "physics"
    if tokens & _MATH_KEYWORDS:
        return "math"
    if tokens & _CODE_KEYWORDS:
        return "code"
    if tokens & _REASONING_KEYWORDS:
        return "reasoning"
    return "general"


def stable_pick(options: list[str], text: str) -> str:
    if not options:
        raise ValueError("stable_pick requires at least one option.")
    digest = sha1(text.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "big") % len(options)
    return options[index]


def stable_seed(text: str, seed: int = 0) -> int:
    digest = sha1(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFF


def lookup_knowledge_fact(text: str, max_rank: int) -> KnowledgeFact | None:
    normalized = " ".join(tokenize(text))
    for fact in _KNOWLEDGE_FACTS:
        normalized_pattern = " ".join(tokenize(fact.pattern))
        if fact.difficulty_rank <= max_rank and normalized_pattern in normalized:
            return fact
    return None


def knowledge_facts() -> tuple[KnowledgeFact, ...]:
    return _KNOWLEDGE_FACTS


def estimate_resource_usage(
    stage_id: StageID,
    word_count: int,
    *,
    base_energy_joules: float,
    base_latency_ms: float,
) -> tuple[float, float]:
    stage_index = int(stage_id)
    energy = base_energy_joules + 0.005 * stage_index + 0.0005 * word_count
    latency = base_latency_ms + 1.5 * stage_index + 0.15 * word_count
    return energy, latency


def quality_proxy(stage_id: StageID, text: str) -> float:
    token_count = max(1, len(tokenize(text)))
    structural_bonus = 0.05 if "[" in text and "]" in text else 0.0
    length_bonus = min(0.20, token_count / 90.0)
    stage_bonus = 0.12 * int(stage_id)
    return clamp01(0.20 + stage_bonus + length_bonus + structural_bonus)


def answer_domain_score(query_text: str, answer_text: str) -> float:
    overlap = lexical_overlap(query_text, answer_text)
    domain = infer_domain(query_text)
    answer_domain = infer_domain(answer_text)
    domain_bonus = 0.08 if domain == answer_domain and domain != "general" else 0.0
    length_bonus = min(0.18, len(tokenize(answer_text)) / 100.0)
    return clamp01(0.12 + 0.60 * overlap + domain_bonus + length_bonus)


def estimate_flops_for_stage(
    stage_id: StageID,
    word_count: int,
    *,
    hidden_dim: int = 64,
    n_collocation: int = 256,
) -> float:
    if stage_id == StageID.REFLEX:
        return 8_000.0 + 400.0 * word_count
    if stage_id == StageID.KNOWLEDGE:
        return 20_000.0 + 900.0 * word_count
    if stage_id == StageID.REASONING:
        return 45_000.0 + 1_500.0 * word_count
    if stage_id == StageID.DEEP_REASON:
        pinn_flops = 2.0 * n_collocation * hidden_dim * hidden_dim
        return 60_000.0 + pinn_flops + 1_200.0 * word_count
    if stage_id == StageID.EXPERT_SELECT:
        return 90_000.0 + 2_500.0 * word_count
    return 50_000.0 + 1_000.0 * word_count


def estimate_resource_usage_from_flops(
    flops: float,
    *,
    flops_per_joule: float,
    flops_per_ms: float,
) -> tuple[float, float]:
    energy = flops / flops_per_joule
    latency = flops / flops_per_ms
    return energy, latency
