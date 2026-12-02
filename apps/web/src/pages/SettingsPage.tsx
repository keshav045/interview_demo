import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { clearSession } from "../lib/auth";

export function SettingsPage() {
  const navigate = useNavigate();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const privacyQuery = useQuery({
    queryKey: ["privacy-info"],
    queryFn: () => api.getPrivacyInfo(),
  });

  async function handleDeleteAccount() {
    setDeleting(true);
    setError(null);
    try {
      await api.deleteAccount();
      clearSession();
      navigate("/", { replace: true });
    } catch (err) {
      setError(err);
      setDeleting(false);
    }
  }

  return (
    <div>
      <h1 style={{ marginTop: 0 }}>Settings and Privacy</h1>
      <ErrorBanner error={error || privacyQuery.error} />

      <section className="card" aria-labelledby="privacy-heading">
        <h2 id="privacy-heading" style={{ marginTop: 0 }}>Data Retention and Provider Policy</h2>
        {privacyQuery.isLoading ? (
          <p role="status">Loading privacy configuration...</p>
        ) : privacyQuery.data ? (
          <div>
            <div className="grid-2" style={{ marginBottom: "1rem" }}>
              <div className="kpi-card">
                <div className="kpi-label">Privacy Mode</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                  {privacyQuery.data.privacy_mode.toUpperCase()}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Active LLM Provider</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                  {privacyQuery.data.llm_provider}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Voice / Speech Engine</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                  STT: {privacyQuery.data.stt_provider || "local"} / TTS: {privacyQuery.data.tts_engine}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Retention Window</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                  {privacyQuery.data.retention_days} days
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Upload Limits</div>
                <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                  {privacyQuery.data.max_upload_mb} MB / {privacyQuery.data.max_pdf_pages} pages
                </div>
              </div>
            </div>

            <p>
              <strong>What is stored: </strong>
              <span>{privacyQuery.data.stored_data_summary}</span>
            </p>
            <p style={{ marginBottom: 0 }}>
              <strong>Cloud provider policy: </strong>
              <span>{privacyQuery.data.cloud_transfer_summary}</span>
            </p>
          </div>
        ) : null}
      </section>

      <section className="card" aria-labelledby="danger-heading">
        <h2 id="danger-heading" style={{ marginTop: 0, color: "var(--danger)" }}>
          Delete Account and All Data
        </h2>
        <p className="muted">
          Permanently remove your account, uploaded resumes, transcripts, scores, retained audio
          files, and PDF reports from disk and database.
        </p>

        {!confirmDelete ? (
          <button
            type="button"
            className="btn btn-danger"
            onClick={() => setConfirmDelete(true)}
          >
            Delete My Account and Data
          </button>
        ) : (
          <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-danger"
              disabled={deleting}
              onClick={() => void handleDeleteAccount()}
            >
              {deleting ? "Deleting Account..." : "Confirm Permanent Deletion"}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={deleting}
              onClick={() => setConfirmDelete(false)}
            >
              Cancel
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
