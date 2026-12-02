"""ReportLab multi-page PDF report generator with Matplotlib radar chart (Section 12.2)."""

import io
from pathlib import Path
from typing import Any, cast
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.projections.polar import PolarAxes
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.schemas.report import ReportDimensions, ReportPayload

_NAVY = colors.HexColor("#0F172A")
_TEAL = colors.HexColor("#0369A1")
_SLATE = colors.HexColor("#475569")
_BORDER = colors.HexColor("#CBD5E1")
_CARD_BG = colors.HexColor("#F8FAFC")
_SOFT_BLUE = colors.HexColor("#E0F2FE")


def _esc(value: object) -> str:
    """Escape dynamic text for ReportLab Paragraph XML markup."""
    return escape(str(value or ""))


def _build_radar_chart_png(dimensions: ReportDimensions) -> bytes:
    """Render a 4-dimension radar chart to PNG bytes using Matplotlib Agg."""
    labels = [
        "Clarity",
        "Depth",
        "Relevance",
        "Confidence\n(N/A)" if dimensions.confidence is None else "Confidence",
    ]
    values = [
        float(dimensions.clarity),
        float(dimensions.depth),
        float(dimensions.relevance),
        float(dimensions.confidence) if dimensions.confidence is not None else 0.0,
    ]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    if dimensions.correctness is not None:
        labels = ["Correctness", "Depth", "Relevance", "Coverage", "Practical", "Clarity"]
        values = [dimensions.correctness, dimensions.depth, dimensions.relevance,
                  dimensions.concept_coverage or 0, dimensions.practical_understanding or 0, dimensions.clarity]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    plot_values = values + [values[0]]
    plot_angles = angles + [angles[0]]

    fig = plt.figure(figsize=(4.4, 4.0))
    ax = cast(PolarAxes, fig.add_subplot(111, polar=True))
    try:
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=8, color="#475569")
        ax.set_xticks(angles)
        ax.set_xticklabels(labels, fontsize=9, fontweight="bold", color="#0F172A")
        ax.grid(color="#CBD5E1", linewidth=0.8)

        ax.plot(plot_angles, plot_values, color="#0284C7", linewidth=2.2)
        ax.fill(plot_angles, plot_values, color="#38BDF8", alpha=0.25)

        title = "Competency Dimensions (0-5 Scale)"
        if dimensions.confidence is None and dimensions.correctness is None:
            title += " | Text Mode: Confidence N/A"
        ax.set_title(title, pad=16, fontsize=10, fontweight="bold", color="#0F172A")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
        return buf.getvalue()
    finally:
        plt.close(fig)


def render_report_pdf(payload: ReportPayload, output_path: Path) -> Path:
    """Render a multi-page InterviewX PDF report to disk cleanly and return its path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "InterviewXTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=_NAVY,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "InterviewXH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=_TEAL,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "InterviewXBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=_NAVY,
        spaceAfter=4,
    )
    muted_style = ParagraphStyle(
        "InterviewXMuted",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=_SLATE,
        spaceAfter=4,
    )

    story: list[Any] = []

    # Page 1: Title, metadata, overall score + band, radar chart, top 3 strengths & gaps
    story.append(Paragraph("InterviewX Evaluation Report", title_style))
    story.append(
        Paragraph(
            f"Candidate Role: <b>{_esc(payload.role_title)}</b> ({_esc(payload.role)}) | "
            f"Level: <b>{_esc(payload.level.title())}</b> | "
            f"Mode: <b>{_esc(payload.mode.title())}</b> | "
            f"Interview ID: {_esc(payload.interview_id)}",
            muted_style,
        )
    )
    story.append(
        Paragraph(
            f"Generated At: {_esc(payload.generated_at.strftime('%Y-%m-%d %H:%M UTC'))}",
            muted_style,
        )
    )
    if payload.meta.used_mock or payload.mock_warning:
        warn_text = payload.mock_warning or "Generated with the mock provider - not a real evaluation"
        warn_box = Table(
            [[Paragraph(f"<b>WARNING: {_esc(warn_text)}</b>", body_style)]],
            colWidths=[6.6 * inch],
        )
        warn_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
                    ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#D97706")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(warn_box)
    story.append(Spacer(1, 8))

    overall_data = [
        ["Role-Fit Score", "Readiness Band", "Interview Score", "Skill Coverage"],
        [
            f"{payload.overall.role_fit_score} / 100",
            payload.overall.band,
            f"{payload.overall.interview_score} / 100",
            f"{round(payload.overall.skill_coverage * 100)}%",
        ],
    ]
    overall_table = Table(overall_data, colWidths=[1.4 * inch, 2.2 * inch, 1.5 * inch, 1.5 * inch])
    overall_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9.5),
                ("BACKGROUND", (0, 1), (-1, 1), _SOFT_BLUE),
                ("TEXTCOLOR", (0, 1), (-1, 1), _NAVY),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 11),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.75, _BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(overall_table)
    story.append(Spacer(1, 10))

    radar_png = _build_radar_chart_png(payload.dimensions)
    radar_img = Image(io.BytesIO(radar_png), width=3.9 * inch, height=3.5 * inch)
    radar_img.hAlign = "CENTER"
    story.append(radar_img)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Top Strengths", h2_style))
    for item in payload.strengths[:3]:
        story.append(Paragraph(f"- {_esc(item)}", body_style))

    story.append(Paragraph("Top Gaps to Address", h2_style))
    for item in payload.gaps[:3]:
        story.append(Paragraph(f"- {_esc(item)}", body_style))

    story.append(PageBreak())

    # Page 2: Skill coverage table + Delivery summary (voice mode)
    story.append(Paragraph("Skill Coverage Analysis", h2_style))
    matched_txt = ", ".join(payload.skills.matched) if payload.skills.matched else "None detected"
    missing_txt = ", ".join(payload.skills.missing) if payload.skills.missing else "None"
    skills_table = Table(
        [
            ["Required Skills Status", "Skills"],
            [
                Paragraph("<b>Matched Skills</b>", body_style),
                Paragraph(_esc(matched_txt), body_style),
            ],
            [
                Paragraph("<b>Missing Required Skills</b>", body_style),
                Paragraph(_esc(missing_txt), body_style),
            ],
        ],
        colWidths=[2.0 * inch, 4.6 * inch],
    )
    skills_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, -1), _CARD_BG),
                ("GRID", (0, 0), (-1, -1), 0.6, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(skills_table)
    story.append(Spacer(1, 14))

    if payload.mode == "voice" and payload.delivery is not None:
        story.append(Paragraph("Voice Delivery Summary", h2_style))
        delivery_table = Table(
            [
                ["Average WPM", "Filler Rate", "Long Pauses (>2s)", "Hedge Rate"],
                [
                    f"{payload.delivery.avg_wpm:.1f}",
                    f"{payload.delivery.filler_rate:.2f}%",
                    str(payload.delivery.long_pauses),
                    f"{payload.delivery.hedge_rate:.2f}%",
                ],
            ],
            colWidths=[1.65 * inch, 1.65 * inch, 1.65 * inch, 1.65 * inch],
        )
        delivery_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _TEAL),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("BACKGROUND", (0, 1), (-1, 1), _CARD_BG),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.6, _BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(delivery_table)
        story.append(Spacer(1, 6))
        story.append(Paragraph(_esc(payload.confidence_note), muted_style))
    else:
        story.append(
            Paragraph(
                "Delivery Summary: Text-only mode selected; delivery confidence is marked N/A "
                "and its weight is redistributed across Clarity, Depth, and Relevance.",
                muted_style,
            )
        )

    story.append(PageBreak())

    # Pages 3+: Per-question evaluation blocks
    if payload.questions:
        story.append(Paragraph("Per-Question Breakdown and Evidence", h2_style))
        for qb in payload.questions:
            block: list[Any] = []
            block.append(
                Paragraph(
                    f"<b>Q{qb.idx} [{_esc(qb.type.upper())} | {_esc(qb.competency)}]:</b> "
                    f"{_esc(qb.question)}",
                    body_style,
                )
            )
            block.append(
                Paragraph(f"<i>Answer Excerpt:</i> {_esc(qb.answer_excerpt)}", muted_style)
            )
            conf_str = "N/A" if qb.scores.confidence is None else str(qb.scores.confidence)
            q_scores = Table(
                [
                    ["Clarity", "Depth", "Relevance", "Confidence"],
                    [
                        f"{qb.scores.clarity}/5",
                        f"{qb.scores.depth}/5",
                        f"{qb.scores.relevance}/5",
                        conf_str if conf_str == "N/A" else f"{conf_str}/5",
                    ],
                ],
                colWidths=[1.65 * inch, 1.65 * inch, 1.65 * inch, 1.65 * inch],
            )
            q_scores.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), _CARD_BG),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            block.append(q_scores)
            block.append(Spacer(1, 4))

            if qb.evidence:
                ev_parts = [f"{_esc(k)}: \"{_esc(v)}\"" for k, v in qb.evidence.items() if v]
                ev_text = "; ".join(ev_parts) if ev_parts else "No verbatim quote captured."
            else:
                ev_text = "No verbatim quote captured."
            block.append(Paragraph(f"<b>Evidence Quotes:</b> {ev_text}", body_style))
            if qb.scores.correctness is not None:
                block.append(Paragraph(
                    f"<b>Technical scores:</b> Correctness {qb.scores.correctness}/5; "
                    f"Coverage {qb.scores.concept_coverage}/5; Practical understanding "
                    f"{qb.scores.practical_understanding if qb.scores.practical_understanding is not None else 'N/A'}.", body_style))
            if qb.reference_ids:
                block.append(Paragraph(f"<b>Reference sources:</b> {_esc(', '.join(qb.reference_ids))}", body_style))
            if qb.factual_errors:
                block.append(Paragraph(f"<b>Factual issues:</b> {_esc('; '.join(qb.factual_errors))}", body_style))
            if "requires_review" in qb.flags:
                block.append(Paragraph("<b>Review needed:</b> References are incomplete or the evaluator is uncertain.", body_style))

            if qb.strengths:
                block.append(
                    Paragraph(
                        f"<b>Strengths:</b> {_esc('; '.join(qb.strengths))}",
                        body_style,
                    )
                )
            if qb.weaknesses:
                block.append(
                    Paragraph(
                        f"<b>Weaknesses:</b> {_esc('; '.join(qb.weaknesses))}",
                        body_style,
                    )
                )
            if qb.better_answer_outline:
                outline_str = " | ".join(_esc(s) for s in qb.better_answer_outline)
                block.append(
                    Paragraph(f"<b>Better-Answer Outline:</b> {outline_str}", body_style)
                )
            block.append(Spacer(1, 10))
            story.append(KeepTogether(block))

        story.append(PageBreak())

    # Last page: 7-day action plan, disclaimer, and provenance metadata
    story.append(Paragraph("7-Day Action Plan", h2_style))
    plan_rows: list[list[Any]] = [["Day", "Linked Q", "Task", "Done When"]]
    for action in payload.action_plan:
        q_link = f"Q{action.linked_question_idx}" if action.linked_question_idx is not None else "Skill"
        plan_rows.append(
            [
                f"Day {action.day}",
                q_link,
                Paragraph(_esc(action.task), body_style),
                Paragraph(_esc(action.done_when), body_style),
            ]
        )
    plan_table = Table(plan_rows, colWidths=[0.65 * inch, 0.75 * inch, 2.75 * inch, 2.45 * inch])
    plan_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, -1), _CARD_BG),
                ("GRID", (0, 0), (-1, -1), 0.6, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(plan_table)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Disclaimer and Evaluation Provenance", h2_style))
    story.append(Paragraph(f"<b>Disclaimer:</b> {_esc(payload.disclaimer)}", body_style))
    story.append(Paragraph(_esc(payload.confidence_note), muted_style))
    story.append(
        Paragraph(
            f"Interviewer: {_esc(payload.meta.interviewer_provider)} / {_esc(payload.meta.interviewer_model)} | "
            f"Judge: {_esc(payload.meta.judge_provider)} / {_esc(payload.meta.judge_model)} | "
            f"Rubric Prompt: {_esc(payload.meta.prompt_version)} | "
            f"Judge Runs: {payload.meta.judge_runs} | "
            f"Coach Prompt: {_esc(payload.meta.coach_prompt_version)}",
            muted_style,
        )
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"InterviewX Report - {payload.role_title}",
    )
    doc.build(story)
    return output_path
