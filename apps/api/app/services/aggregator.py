"""Score aggregation formulas and role-fit band computation (Section 11.4)."""

import statistics
from typing import Any

from app.schemas.resume import ResumeProfile
from app.services.delivery_metrics import load_scoring_config
from app.services.role_loader import RoleProfile

ONLINE_WEIGHTS = {"correctness": .30, "depth": .20, "relevance": .15,
                  "concept_coverage": .15, "practical_understanding": .10, "clarity": .10}


def compute_online_score(scores: dict[str, Any]) -> float:
    applicable = {key: weight for key, weight in ONLINE_WEIGHTS.items() if scores.get(key) is not None}
    if not applicable:
        return 0.0
    return round(20 * sum(float(scores[key]) * weight for key, weight in applicable.items()) / sum(applicable.values()), 2)


def compute_answer_score(
    clarity: int,
    depth: int,
    relevance: int,
    confidence: int | None = None,
) -> tuple[float, float]:
    """Return (answer_score_1_5, answer_score_100) using Section 11.4 weights."""
    agg = load_scoring_config().get("aggregation", {})
    if confidence is None:
        w = agg.get("text_only_weights", {"depth": 0.4375, "clarity": 0.3125, "relevance": 0.25})
        score_1_5 = (
            float(w["depth"]) * depth
            + float(w["clarity"]) * clarity
            + float(w["relevance"]) * relevance
        )
    else:
        w = agg.get(
            "answer_weights",
            {"depth": 0.35, "clarity": 0.25, "relevance": 0.20, "confidence": 0.20},
        )
        score_1_5 = (
            float(w["depth"]) * depth
            + float(w["clarity"]) * clarity
            + float(w["relevance"]) * relevance
            + float(w["confidence"]) * confidence
        )
    score_100 = ((score_1_5 - 1.0) / 4.0) * 100.0
    return round(score_1_5, 3), round(score_100, 2)


def get_role_fit_band(role_fit_score: float) -> str:
    """Map 0..100 role_fit_score to interpretation band."""
    bands = load_scoring_config().get("aggregation", {}).get("bands", {})
    if role_fit_score >= float(bands.get("strong_min", 80.0)):
        return "Strong"
    if role_fit_score >= float(bands.get("good_min", 65.0)):
        return "Good, minor gaps"
    if role_fit_score >= float(bands.get("needs_work_min", 50.0)):
        return "Needs work"
    return "Not ready yet"


def compute_skill_coverage(
    profile: ResumeProfile, role_profile: RoleProfile
) -> tuple[list[str], list[str], float]:
    """Compare normalized resume skills against required role skills."""
    candidate_lower = {s.lower() for s in profile.skills}
    matched: list[str] = []
    missing: list[str] = []
    for req in role_profile.required_skills:
        if req.lower() in candidate_lower:
            matched.append(req)
        else:
            missing.append(req)
    total = len(role_profile.required_skills)
    coverage = (len(matched) / total) if total > 0 else 1.0
    return matched, missing, round(coverage, 3)


def aggregate_interview_scores(
    scored_questions: list[dict[str, Any]],
    profile: ResumeProfile,
    role_profile: RoleProfile,
) -> dict[str, Any]:
    """Aggregate per-question scores, dimensions, skill coverage, and role-fit score."""
    comp_weights = {c.name: float(c.weight) for c in role_profile.competencies}
    mean_weight = (
        statistics.mean(comp_weights.values()) if comp_weights else 1.0
    )

    weighted_sum = 0.0
    weight_total = 0.0
    clarities: list[int] = []
    depths: list[int] = []
    relevances: list[int] = []
    confidences: list[int] = []

    for item in scored_questions:
        c = int(item["clarity"])
        d = int(item["depth"])
        r = int(item["relevance"])
        conf = item.get("confidence")
        conf_int = int(conf) if conf is not None else None

        _, score_100 = compute_answer_score(c, d, r, conf_int)
        if item.get("correctness") is not None:
            score_100 = compute_online_score(item)
        q_type = str(item.get("type", "technical"))
        w = mean_weight if q_type == "resume" else comp_weights.get(str(item.get("competency", "")), mean_weight)
        weighted_sum += score_100 * w
        weight_total += w

        clarities.append(c)
        depths.append(d)
        relevances.append(r)
        if conf_int is not None:
            confidences.append(conf_int)

    interview_score = round((weighted_sum / weight_total) if weight_total > 0 else 0.0, 2)
    matched_skills, missing_skills, skill_coverage = compute_skill_coverage(profile, role_profile)

    rf_weights = (
        load_scoring_config()
        .get("aggregation", {})
        .get("role_fit_weights", {"interview_score": 0.70, "skill_coverage": 0.30})
    )
    role_fit_score = round(
        float(rf_weights.get("interview_score", 0.70)) * interview_score
        + float(rf_weights.get("skill_coverage", 0.30)) * (100.0 * skill_coverage),
        1,
    )
    band = get_role_fit_band(role_fit_score)

    return {
        "overall": {
            "role_fit_score": int(round(role_fit_score)),
            "band": band,
            "interview_score": int(round(interview_score)),
            "skill_coverage": skill_coverage,
        },
        "dimensions": {
            **{name: round(statistics.mean(float(q[name]) for q in scored_questions if q.get(name) is not None), 2)
               if any(q.get(name) is not None for q in scored_questions) else None
               for name in ("correctness", "concept_coverage", "practical_understanding")},
            "clarity": round(statistics.mean(clarities), 2) if clarities else 0.0,
            "depth": round(statistics.mean(depths), 2) if depths else 0.0,
            "relevance": round(statistics.mean(relevances), 2) if relevances else 0.0,
            "confidence": round(statistics.mean(confidences), 2) if confidences else None,
        },
        "skills": {
            "matched": matched_skills,
            "missing": missing_skills,
        },
    }
