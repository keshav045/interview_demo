import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";

export function ProcessingPage() {
  const { interviewId = "" } = useParams();
  const navigate = useNavigate();

  const pollQuery = useQuery({
    queryKey: ["report-poll", interviewId],
    queryFn: () => api.getReport(interviewId),
    enabled: Boolean(interviewId),
    refetchInterval: (query) => (query.state.data?.ready ? false : 1000),
  });

  useEffect(() => {
    if (pollQuery.data?.ready) {
      navigate(`/report/${interviewId}`, { replace: true });
    }
  }, [pollQuery.data, interviewId, navigate]);

  return (
    <section className="card" style={{ maxWidth: "620px", margin: "2rem auto" }} role="status" aria-live="polite">
      <span className="badge badge-info">Building Report</span>
      <h1 style={{ margin: "0.65rem 0 0.5rem" }}>Evaluating your interview responses</h1>
      <p className="muted">
        {pollQuery.data && !pollQuery.data.ready ? pollQuery.data.pending.message :
          "Checking answer evidence, scoring your responses, and preparing your PDF coaching report."}
      </p>

      <div className="progress-track" style={{ margin: "1rem 0" }}>
        <div className="progress-fill" style={{ width: "68%" }} />
      </div>

      <ErrorBanner error={pollQuery.error} onRetry={() => void pollQuery.refetch()} />
      {pollQuery.error ? <button type="button" className="btn btn-secondary" onClick={() => {
        void api.retryEvaluation(interviewId).then(() => pollQuery.refetch()).catch(() => pollQuery.refetch());
      }}>Retry saved evaluation</button> : null}

      <ul style={{ paddingLeft: "1.2rem", margin: 0 }}>
        <li>Evaluating technical correctness, depth, coverage, relevance, practical understanding, and clarity</li>
        <li>Checking required skills coverage against role profile</li>
        <li>Building linked strengths, gaps, and 7-day action plan</li>
      </ul>
    </section>
  );
}
