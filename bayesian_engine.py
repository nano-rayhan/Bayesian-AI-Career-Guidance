"""A small, transparent Naive-Bayes Bayesian Network for career guidance.

Network structure:
Career -> GPA_Level
Career -> Programming_Level
Career -> Math_Level
Career -> Interest_SE
Career -> Interest_AI
Career -> Interest_Networking

The evidence nodes are conditionally independent given Career (Naive Bayes
assumption). Exact inference uses Bayes' theorem. Approximate inference uses
likelihood weighting / Monte Carlo sampling from the prior.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

CAREERS = [
    "Software Engineering",
    "Artificial Intelligence",
    "Networking & Cybersecurity",
]

FEATURES = {
    "GPA_Level": ["Lower", "Higher"],
    "Programming_Level": ["Basic", "Strong"],
    "Math_Level": ["Basic", "Strong"],
    "Interest_SE": ["No", "Yes"],
    "Interest_AI": ["No", "Yes"],
    "Interest_Networking": ["No", "Yes"],
}

# Prior P(Career). These are illustrative model assumptions, not population statistics.
PRIORS = {
    "Software Engineering": 0.40,
    "Artificial Intelligence": 0.30,
    "Networking & Cybersecurity": 0.30,
}

# Likelihoods P(feature=value | Career).
# Each pair is [probability of first state, probability of second state].
CPTS = {
    "Software Engineering": {
        "GPA_Level": {"Lower": 0.35, "Higher": 0.65},
        "Programming_Level": {"Basic": 0.30, "Strong": 0.70},
        "Math_Level": {"Basic": 0.55, "Strong": 0.45},
        "Interest_SE": {"No": 0.20, "Yes": 0.80},
        "Interest_AI": {"No": 0.65, "Yes": 0.35},
        "Interest_Networking": {"No": 0.70, "Yes": 0.30},
    },
    "Artificial Intelligence": {
        "GPA_Level": {"Lower": 0.25, "Higher": 0.75},
        "Programming_Level": {"Basic": 0.35, "Strong": 0.65},
        "Math_Level": {"Basic": 0.20, "Strong": 0.80},
        "Interest_SE": {"No": 0.55, "Yes": 0.45},
        "Interest_AI": {"No": 0.15, "Yes": 0.85},
        "Interest_Networking": {"No": 0.75, "Yes": 0.25},
    },
    "Networking & Cybersecurity": {
        "GPA_Level": {"Lower": 0.40, "Higher": 0.60},
        "Programming_Level": {"Basic": 0.55, "Strong": 0.45},
        "Math_Level": {"Basic": 0.60, "Strong": 0.40},
        "Interest_SE": {"No": 0.70, "Yes": 0.30},
        "Interest_AI": {"No": 0.70, "Yes": 0.30},
        "Interest_Networking": {"No": 0.15, "Yes": 0.85},
    },
}

@dataclass
class InferenceResult:
    probabilities: Dict[str, float]
    method: str
    samples: int = 0


def validate_evidence(evidence: Dict[str, str]) -> None:
    for feature, value in evidence.items():
        if feature not in FEATURES:
            raise ValueError(f"Unknown evidence variable: {feature}")
        if value not in FEATURES[feature]:
            raise ValueError(f"Invalid value {value!r} for {feature}")


def exact_inference(evidence: Dict[str, str]) -> InferenceResult:
    """Compute P(Career | evidence) exactly by Bayes' theorem."""
    validate_evidence(evidence)
    unnormalized = {}
    for career in CAREERS:
        likelihood = 1.0
        for feature, observed_value in evidence.items():
            likelihood *= CPTS[career][feature][observed_value]
        unnormalized[career] = PRIORS[career] * likelihood

    total = sum(unnormalized.values())
    if total == 0:
        raise ValueError("Evidence has zero probability under the current model.")
    posterior = {career: value / total for career, value in unnormalized.items()}
    return InferenceResult(posterior, "Exact Bayesian inference")


def approximate_inference(
    evidence: Dict[str, str], samples: int = 20000, seed: int = 7
) -> InferenceResult:
    """Likelihood-weighting Monte Carlo approximation of P(Career | evidence).

    Draw Career from its prior and weight each draw by P(evidence | Career).
    The normalized accumulated weights approximate the posterior.
    """
    validate_evidence(evidence)
    if samples < 100:
        raise ValueError("Use at least 100 samples for a meaningful approximation.")

    rng = np.random.default_rng(seed)
    career_names = np.array(CAREERS)
    prior_probs = np.array([PRIORS[c] for c in CAREERS], dtype=float)
    draws = rng.choice(career_names, size=samples, p=prior_probs)

    weights = {career: 0.0 for career in CAREERS}
    for career in draws:
        weight = 1.0
        career = str(career)
        for feature, observed_value in evidence.items():
            weight *= CPTS[career][feature][observed_value]
        weights[career] += weight

    total = sum(weights.values())
    posterior = {career: value / total for career, value in weights.items()}
    return InferenceResult(posterior, "Approximate inference (likelihood weighting)", samples)


def evidence_from_profile(gpa: float, programming: int, math_skill: int, interests: List[str]):
    """Convert UI values to discrete evidence states."""
    return {
        "GPA_Level": "Higher" if gpa >= 3.0 else "Lower",
        "Programming_Level": "Strong" if programming >= 3 else "Basic",
        "Math_Level": "Strong" if math_skill >= 3 else "Basic",
        "Interest_SE": "Yes" if "Software Engineering" in interests else "No",
        "Interest_AI": "Yes" if "Artificial Intelligence" in interests else "No",
        "Interest_Networking": "Yes" if "Networking & Cybersecurity" in interests else "No",
    }


def explain_evidence(evidence: Dict[str, str]) -> List[str]:
    descriptions = {
        "GPA_Level": "Academic performance",
        "Programming_Level": "Programming skill",
        "Math_Level": "Mathematics skill",
        "Interest_SE": "Software Engineering interest",
        "Interest_AI": "Artificial Intelligence interest",
        "Interest_Networking": "Networking and Cybersecurity interest",
    }
    return [f"{descriptions[k]} = {v}" for k, v in evidence.items()]
