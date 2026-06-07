"""Aggregate comment annotations per work."""

from __future__ import annotations

from typing import Any, Optional

from src.config import QUADRANT_THRESHOLDS, SCORE_RELIABILITY


def classify_quadrant(
    x: float,
    y: float,
    confidence: float,
    axis_threshold: float = 0.2,
    confidence_threshold: float = 0.5,
) -> str:
    if confidence < confidence_threshold:
        return "unclear"
    if x >= axis_threshold and y >= axis_threshold:
        return "internal_analytical"
    if x < axis_threshold and y >= axis_threshold:
        return "internal_emotional"
    if x >= axis_threshold and y < axis_threshold:
        return "external_analytical"
    return "external_emotional"


def compute_score_reliability_index(
    ratios: dict[str, float],
    means: dict[str, float],
    weights: Optional[dict] = None,
) -> float:
    w = weights or SCORE_RELIABILITY
    raw = (
        w.get("w_internal_analytical", 0.35) * ratios.get("internal_analytical", 0)
        + w.get("w_internal_emotional", 0.20) * ratios.get("internal_emotional", 0)
        + w.get("w_external_analytical", 0.15) * ratios.get("external_analytical", 0)
        + w.get("w_specificity", 0.15) * means.get("specificity", 0)
        + w.get("w_reasoning", 0.15) * means.get("reasoning", 0)
        - w.get("w_external_emotional_neg", 0.25) * ratios.get("external_emotional", 0)
        - w.get("w_identity_neg", 0.15) * means.get("identity_score", 0)
    )
    norm = w.get("normalize", {})
    raw_min = float(norm.get("raw_min", -0.4))
    raw_max = float(norm.get("raw_max", 0.85))
    if raw_max <= raw_min:
        return max(0.0, min(100.0, raw * 100))
    scaled = (raw - raw_min) / (raw_max - raw_min) * 100
    return max(0.0, min(100.0, scaled))


def aggregate_work_annotations(
    annotations: list[dict[str, Any]],
    thresholds: Optional[dict] = None,
) -> dict[str, Any]:
    th = thresholds or QUADRANT_THRESHOLDS
    axis = float(th.get("axis", 0.2))
    conf_th = float(th.get("confidence_unclear", 0.5))

    total = len(annotations)
    if total == 0:
        return {
            "total_comments": 0,
            "mean_x": None,
            "mean_y": None,
            "mean_specificity": None,
            "mean_reasoning": None,
            "mean_emotional_intensity": None,
            "mean_identity_score": None,
            "internal_analytical_ratio": 0,
            "internal_emotional_ratio": 0,
            "external_analytical_ratio": 0,
            "external_emotional_ratio": 0,
            "mixed_ratio": 0,
            "unclear_ratio": 0,
            "comment_homogeneity": None,
            "score_reliability_index": None,
        }

    quadrants: dict[str, int] = {
        "internal_analytical": 0,
        "internal_emotional": 0,
        "external_analytical": 0,
        "external_emotional": 0,
        "mixed": 0,
        "unclear": 0,
    }

    sum_x = sum_y = sum_spec = sum_reas = sum_emo = sum_id = 0.0
    for a in annotations:
        x = float(a["x"])
        y = float(a["y"])
        conf = float(a.get("confidence", 0))
        sum_x += x
        sum_y += y
        sum_spec += float(a.get("specificity", 0))
        sum_reas += float(a.get("reasoning", 0))
        sum_emo += float(a.get("emotional_intensity", 0))
        sum_id += float(a.get("identity_score", 0))
        q = classify_quadrant(x, y, conf, axis, conf_th)
        quadrants[q] += 1

    ratios = {k: v / total for k, v in quadrants.items()}
    means = {
        "x": sum_x / total,
        "y": sum_y / total,
        "specificity": sum_spec / total,
        "reasoning": sum_reas / total,
        "emotional_intensity": sum_emo / total,
        "identity_score": sum_id / total,
    }

    score_idx = compute_score_reliability_index(ratios, means)

    return {
        "total_comments": total,
        "mean_x": means["x"],
        "mean_y": means["y"],
        "mean_specificity": means["specificity"],
        "mean_reasoning": means["reasoning"],
        "mean_emotional_intensity": means["emotional_intensity"],
        "mean_identity_score": means["identity_score"],
        "internal_analytical_ratio": ratios["internal_analytical"],
        "internal_emotional_ratio": ratios["internal_emotional"],
        "external_analytical_ratio": ratios["external_analytical"],
        "external_emotional_ratio": ratios["external_emotional"],
        "mixed_ratio": ratios["mixed"],
        "unclear_ratio": ratios["unclear"],
        "comment_homogeneity": None,
        "score_reliability_index": score_idx,
    }


def run_analysis_for_run(conn, run_id: int) -> int:
    from src.db import insert_work_analysis

    works = conn.execute(
        """
        SELECT DISTINCT w.id AS work_id, w.subject_id
        FROM works w
        INNER JOIN comments c ON c.subject_id = w.subject_id
        INNER JOIN comment_annotations ca ON ca.comment_id = c.id AND ca.run_id = ?
        ORDER BY w.rank IS NULL, w.rank ASC
        """,
        (run_id,),
    ).fetchall()

    count = 0
    for work in works:
        rows = conn.execute(
            """
            SELECT ca.x, ca.y, ca.specificity, ca.reasoning,
                   ca.emotional_intensity, ca.identity_score, ca.confidence, ca.quadrant
            FROM comment_annotations ca
            INNER JOIN comments c ON c.id = ca.comment_id
            WHERE c.subject_id = ? AND ca.run_id = ?
            """,
            (work["subject_id"], run_id),
        ).fetchall()
        annos = [dict(r) for r in rows]
        agg = aggregate_work_annotations(annos)
        insert_work_analysis(
            conn,
            {"work_id": work["work_id"], "run_id": run_id, **agg},
        )
        count += 1
    return count
