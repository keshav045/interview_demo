import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import { api } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";

export function ReportPage() {
  const { interviewId = "" } = useParams();
  const navigate = useNavigate();

  const [expandedQ, setExpandedQ] = useState<Record<number, boolean>>({ 1: true });
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [actionError, setActionError] = useState<unknown>(null);

  const reportQuery = useQuery({
    queryKey: ["report", interviewId],
    queryFn: () => api.getReport(interviewId),
    enabled: Boolean(interviewId),
    refetchInterval: (query) => (query.state.data && !query.state.data.ready ? 1000 : false),
  });

  async function handleDownloadPdf() {
    setDownloadingPdf(true);
    setActionError(null);
    try {
      const blob = await api.downloadReportPdf(interviewId);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `interviewx_report_${interviewId}.pdf`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setActionError(err);
    } finally {
      setDownloadingPdf(false);
    }
  }

  async function handleDeleteInterview() {
    setDeleting(true);
    setActionError(null);
    try {
      await api.deleteInterview(interviewId);
      navigate("/history");
    } catch (err) {
      setActionError(err);
      setDeleting(false);
    }
  }

  if (reportQuery.isLoading) {
    return (
      <div className="card" role="status">
        Loading evaluation report...
      </div>
    );
  }

  if (reportQuery.error) {
    return <ErrorBanner error={reportQuery.error} onRetry={() => void reportQuery.refetch()} />;
  }

  if (reportQuery.data && !reportQuery.data.ready) {
    return (
      <div className="card" role="status">
        <h1>Report still processing...</h1>
        <p className="muted">{reportQuery.data.pending.message}</p>
      </div>
    );
  }

  const report = reportQuery.data?.report;
  if (!report) return null;

  const radarData = [
    ...(report.dimensions.correctness != null ? [
      { dimension: "Correctness", score: report.dimensions.correctness, fullMark: 5 },
      { dimension: "Concept Coverage", score: report.dimensions.concept_coverage ?? 0, fullMark: 5 },
      { dimension: "Practical", score: report.dimensions.practical_understanding ?? 0, fullMark: 5 },
    ] : []),
    { dimension: "Clarity", score: report.dimensions.clarity, fullMark: 5 },
    { dimension: "Depth", score: report.dimensions.depth, fullMark: 5 },
    { dimension: "Relevance", score: report.dimensions.relevance, fullMark: 5 },
    ...(report.dimensions.correctness == null ? [{
      dimension: report.dimensions.confidence === null ? "Confidence (N/A)" : "Confidence",
      score: report.dimensions.confidence ?? 0,
      fullMark: 5,
    }] : []),
  ];

  return (
    <div>
      <div className="row-between" style={{ marginBottom: "1rem" }}>
        <div>
          <h1 style={{ margin: 0 }}>{report.role_title} Evaluation Report</h1>
          <p className="muted" style={{ margin: "0.2rem 0 0" }}>
            Level: {report.level} | Mode: {report.mode} | Interview ID: {report.interview_id}
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={handleDownloadPdf}
            disabled={downloadingPdf}
          >
            {downloadingPdf ? "Preparing PDF..." : "Download PDF"}
          </button>
          <button
            type="button"
            className="btn btn-danger"
            onClick={handleDeleteInterview}
            disabled={deleting}
          >
            {deleting ? "Deleting..." : "Delete Data"}
          </button>
        </div>
      </div>

      <ErrorBanner error={actionError} />

      {report.meta.used_mock || report.mock_warning ? (
        <div className="banner banner-warning" role="alert">
          <strong>Mock Provider Warning: </strong>
          {report.mock_warning || "Generated with the mock provider - not a real evaluation"}
        </div>
      ) : null}

      <div className="banner banner-info">
        <strong>Notice: </strong>
        {report.disclaimer}
      </div>

      <section className="grid-4" style={{ marginBottom: "1rem" }} aria-label="Overall evaluation scores">
        <div className="kpi-card">
          <div className="kpi-label">Role-Fit Score</div>
          <div className="kpi-value">{report.overall.role_fit_score} / 100</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Readiness Band</div>
          <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
            {report.overall.band}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Interview Score</div>
          <div className="kpi-value">{report.overall.interview_score} / 100</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Skill Coverage</div>
          <div className="kpi-value">{Math.round(report.overall.skill_coverage * 100)}%</div>
        </div>
      </section>

      <div className="grid-2">
        <section className="card" aria-labelledby="radar-heading">
          <h2 id="radar-heading" style={{ marginTop: 0 }}>Dimension Breakdown (1-5)</h2>
          <div style={{ width: "100%", height: "280px" }}>
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid />
                <PolarAngleAxis dataKey="dimension" />
                <PolarRadiusAxis angle={30} domain={[0, 5]} />
                <Radar
                  name="Score"
                  dataKey="score"
                  stroke="#0284c7"
                  fill="#38bdf8"
                  fillOpacity={0.35}
                />
                <Tooltip />
              </RadarChart>
            </ResponsiveContainer>
          </div>
          {report.dimensions.correctness != null ? (
            <p className="muted" style={{ marginBottom: 0 }}>
              Technical score weights: correctness 30%, depth 20%, relevance 15%, concept coverage 15%, practical understanding 10%, clarity 10%. Delivery confidence does not affect this score.
            </p>
          ) : report.dimensions.confidence === null ? (
            <p className="muted" style={{ marginBottom: 0 }}>
              Text-only interview mode: Confidence is N/A and its weight is redistributed cleanly
              across Depth (43.75%), Clarity (31.25%), and Relevance (25%).
            </p>
          ) : (
            <p className="muted" style={{ marginBottom: 0 }}>{report.confidence_note}</p>
          )}
        </section>

        <section className="card" aria-labelledby="skills-heading">
          <h2 id="skills-heading" style={{ marginTop: 0 }}>Skills Gap Analysis</h2>
          <div style={{ marginBottom: "0.9rem" }}>
            <strong>Matched Required Skills</strong>
            <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", marginTop: "0.4rem" }}>
              {report.skills.matched.length > 0 ? (
                report.skills.matched.map((skill) => (
                  <span key={skill} className="badge badge-success">
                    {skill}
                  </span>
                ))
              ) : (
                <span className="muted">None matched</span>
              )}
            </div>
          </div>

          <div style={{ marginBottom: "1rem" }}>
            <strong>Missing Required Skills</strong>
            <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", marginTop: "0.4rem" }}>
              {report.skills.missing.length > 0 ? (
                report.skills.missing.map((skill) => (
                  <span key={skill} className="badge badge-danger">
                    {skill}
                  </span>
                ))
              ) : (
                <span className="muted">No required skills missing</span>
              )}
            </div>
          </div>

          <h3 style={{ fontSize: "1rem", margin: "1rem 0 0.4rem" }}>Voice Delivery Metrics</h3>
          {report.delivery ? (
            <div className="grid-2">
              <div className="kpi-card">
                <div className="kpi-label">Avg WPM</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>{report.delivery.avg_wpm}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Filler Rate</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>{report.delivery.filler_rate}%</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Hedge Rate</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>{report.delivery.hedge_rate}%</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Long Pauses (&gt;2s)</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>{report.delivery.long_pauses}</div>
              </div>
            </div>
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              Delivery timing metrics apply to voice mode only.
            </p>
          )}
        </section>
      </div>

      <div className="grid-2">
        <section className="card">
          <h2 style={{ marginTop: 0 }}>Top Strengths</h2>
          <ul style={{ paddingLeft: "1.2rem", margin: 0 }}>
            {report.strengths.map((item, idx) => (
              <li key={idx} style={{ marginBottom: "0.35rem" }}>{item}</li>
            ))}
          </ul>
        </section>
        <section className="card">
          <h2 style={{ marginTop: 0 }}>Key Gaps to Address</h2>
          <ul style={{ paddingLeft: "1.2rem", margin: 0 }}>
            {report.gaps.map((item, idx) => (
              <li key={idx} style={{ marginBottom: "0.35rem" }}>{item}</li>
            ))}
          </ul>
        </section>
      </div>

      <section className="card" aria-labelledby="questions-heading">
        <h2 id="questions-heading" style={{ marginTop: 0 }}>Per-Question Evidence and Breakdown</h2>
        {report.questions.map((q) => {
          const isOpen = Boolean(expandedQ[q.idx]);
          return (
            <div key={q.idx} className="accordion-item">
              <button
                type="button"
                className="accordion-trigger"
                aria-expanded={isOpen}
                onClick={() => setExpandedQ((prev) => ({ ...prev, [q.idx]: !prev[q.idx] }))}
              >
                <span>
                  Q{q.idx} [{q.type} | {q.competency}] - {q.question}
                </span>
                <span className="badge badge-info">
                  C:{q.scores.clarity} D:{q.scores.depth} R:{q.scores.relevance}
                </span>
              </button>
              {isOpen ? (
                <div className="accordion-panel">
                  {q.scores.correctness != null ? <p>Correctness: {q.scores.correctness}/5 · Concept coverage: {q.scores.concept_coverage}/5 · Practical understanding: {q.scores.practical_understanding ?? "N/A"}</p> : null}
                  {q.flags.includes("requires_review") ? <p className="banner banner-info">This score needs review because the available references were incomplete or the evaluator was uncertain.</p> : null}
                  {q.reference_ids?.length ? <p><strong>Reference sources: </strong>{q.reference_ids.join(", ")}</p> : null}
                  {q.factual_errors?.length ? <p><strong>Factual issues: </strong>{q.factual_errors.join("; ")}</p> : null}
                  <p>
                    <strong>Your Answer Excerpt: </strong>
                    <span>{q.answer_excerpt}</span>
                  </p>
                  <div style={{ margin: "0.75rem 0" }}>
                    <strong>Verbatim Evidence Quotes:</strong>
                    {Object.entries(q.evidence).length > 0 ? (
                      Object.entries(q.evidence).map(([dim, quote]) => (
                        <blockquote key={dim} className="quote-box">
                          <strong>{dim}: </strong>
                          <span>&ldquo;{quote}&rdquo;</span>
                        </blockquote>
                      ))
                    ) : (
                      <p className="muted">No verbatim evidence quote recorded.</p>
                    )}
                  </div>
                  {q.strengths.length > 0 ? (
                    <p>
                      <strong>Strengths: </strong>
                      <span>{q.strengths.join("; ")}</span>
                    </p>
                  ) : null}
                  {q.weaknesses.length > 0 ? (
                    <p>
                      <strong>Weaknesses: </strong>
                      <span>{q.weaknesses.join("; ")}</span>
                    </p>
                  ) : null}
                  {q.better_answer_outline.length > 0 ? (
                    <div>
                      <strong>Better-Answer Outline:</strong>
                      <ul style={{ paddingLeft: "1.2rem", marginTop: "0.3rem" }}>
                        {q.better_answer_outline.map((step, i) => (
                          <li key={i}>{step}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </section>

      <section className="card" aria-labelledby="plan-heading">
        <h2 id="plan-heading" style={{ marginTop: 0 }}>7-Day Action Plan</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Day</th>
                <th>Link</th>
                <th>Task</th>
                <th>Done When</th>
              </tr>
            </thead>
            <tbody>
              {report.action_plan.map((item, idx) => (
                <tr key={idx}>
                  <td>Day {item.day}</td>
                  <td>{item.linked_question_idx ? `Q${item.linked_question_idx}` : "Skill"}</td>
                  <td>{item.task}</td>
                  <td>{item.done_when}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted" style={{ marginTop: "0.85rem", marginBottom: 0 }}>
          Provenance: Interviewer {report.meta.interviewer_provider} ({report.meta.interviewer_model}) |{" "}
          Judge {report.meta.judge_provider} ({report.meta.judge_model}) | Rubric{" "}
          {report.meta.prompt_version} | Runs {report.meta.judge_runs} | Coach{" "}
          {report.meta.coach_prompt_version}
        </p>
      </section>
    </div>
  );
}
