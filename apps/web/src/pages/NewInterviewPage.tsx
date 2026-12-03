import { ChangeEvent, DragEvent, FormEvent, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import {
  api,
  type Experience,
  type Project,
  type ResumeDetailResponse,
  type ResumeProfile,
} from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";

export function NewInterviewPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const rolesQuery = useQuery({
    queryKey: ["roles"],
    queryFn: () => api.getRoles(),
  });
  const privacyQuery = useQuery({
    queryKey: ["privacy-info"],
    queryFn: () => api.getPrivacyInfo(),
  });

  const [dragging, setDragging] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploading, setUploading] = useState(false);
  const [savingProfile, setSavingProfile] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saveMessage, setSaveMessage] = useState<string>("");
  const [cloudConsent, setCloudConsent] = useState(false);

  const [resumeDetail, setResumeDetail] = useState<ResumeDetailResponse | null>(null);
  const [skillsText, setSkillsText] = useState("");
  const [projects, setProjects] = useState<Project[]>([]);
  const [experience, setExperience] = useState<Experience[]>([]);

  const [role, setRole] = useState("genai_engineer");
  const [level, setLevel] = useState<"junior" | "mid" | "senior">("junior");
  const [mode, setMode] = useState<"text" | "voice">("text");
  const [numQuestions, setNumQuestions] = useState<number>(5);
  const [jdText, setJdText] = useState("");

  useEffect(() => {
    const roles = rolesQuery.data?.roles || [];
    if (roles.length > 0 && !roles.some((r) => r.id === role)) {
      setRole(roles[0].id);
    }
  }, [rolesQuery.data, role]);

  const selectedRole = rolesQuery.data?.roles.find((r) => r.id === role);

  async function processFile(file: File) {
    if (privacyQuery.data?.cloud_consent_required && !cloudConsent) {
      setError(new Error("Confirm cloud processing before uploading your resume."));
      return;
    }
    setError(null);
    setSaveMessage("");
    setUploading(true);
    setUploadProgress(10);
    try {
      const res = await api.uploadResume(file, cloudConsent, (pct) => setUploadProgress(pct));
      setUploadProgress(100);
      setResumeDetail(res);
      setSkillsText((res.profile.skills || []).join(", "));
      setProjects(res.profile.projects || []);
      setExperience(res.profile.experience || []);
    } catch (err) {
      setError(err);
    } finally {
      setUploading(false);
    }
  }

  function handleFileChange(evt: ChangeEvent<HTMLInputElement>) {
    const f = evt.target.files?.[0];
    if (f) void processFile(f);
  }

  function handleDrop(evt: DragEvent<HTMLDivElement>) {
    evt.preventDefault();
    setDragging(false);
    const f = evt.dataTransfer.files?.[0];
    if (f) void processFile(f);
  }

  function buildEditedProfile(): ResumeProfile | null {
    if (!resumeDetail) return null;
    const skills = skillsText
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    return {
      ...resumeDetail.profile,
      skills,
      projects,
      experience,
    };
  }

  async function handleSaveProfile() {
    if (!resumeDetail) return;
    const edited = buildEditedProfile();
    if (!edited) return;
    setSavingProfile(true);
    setError(null);
    setSaveMessage("");
    try {
      const updated = await api.updateResumeProfile(resumeDetail.resume_id, edited);
      setResumeDetail(updated);
      setSkillsText((updated.profile.skills || []).join(", "));
      setProjects(updated.profile.projects || []);
      setExperience(updated.profile.experience || []);
      setSaveMessage("Profile changes saved.");
    } catch (err) {
      setError(err);
    } finally {
      setSavingProfile(false);
    }
  }

  async function handleStartInterview(evt: FormEvent) {
    evt.preventDefault();
    if (!resumeDetail) return;
    setStarting(true);
    setError(null);
    try {
      const edited = buildEditedProfile();
      if (edited) {
        await api.updateResumeProfile(resumeDetail.resume_id, edited);
      }
      const created = await api.createInterview({
        resume_id: resumeDetail.resume_id,
        role,
        level,
        mode,
        num_questions: numQuestions,
        jd_text: jdText.trim() ? jdText.trim() : null,
      });
      navigate(`/interview/${created.interview_id}`);
    } catch (err) {
      setError(err);
    } finally {
      setStarting(false);
    }
  }

  return (
    <div>
      <h1 style={{ marginTop: 0 }}>New Mock Interview</h1>
      <ErrorBanner error={error || rolesQuery.error} />

      <section className="card" aria-labelledby="upload-heading">
        <h2 id="upload-heading" style={{ marginTop: 0 }}>1. Upload Your Resume (PDF or DOCX)</h2>
        {privacyQuery.data?.cloud_consent_required ? (
          <div className="banner banner-info" style={{ marginBottom: "0.9rem" }}>
            <label style={{ display: "flex", alignItems: "flex-start", gap: "0.55rem" }}>
              <input
                type="checkbox"
                checked={cloudConsent}
                onChange={(event) => setCloudConsent(event.target.checked)}
              />
              <span>
                I consent to sending redacted résumé content and interview text to the configured
                cloud AI provider for this practice interview. {privacyQuery.data.cloud_transfer_summary}
              </span>
            </label>
          </div>
        ) : null}
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          aria-label="Upload PDF or DOCX resume"
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
          }}
        >
          <p style={{ margin: "0 0 0.5rem", fontWeight: 600 }}>
            Drag and drop a PDF or DOCX resume here, or click to select a file
          </p>
          <p className="muted" style={{ margin: 0 }}>
            Max 5 MB, 6 PDF pages. Text stays inside isolated sandbox delimiters.
          </p>
        </div>

        <input
          id="resume-file-input"
          ref={fileInputRef}
          type="file"
          accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
          onChange={handleFileChange}
          style={{ position: "absolute", width: "1px", height: "1px", opacity: 0, overflow: "hidden" }}
          aria-label="Resume file input"
        />

        {uploading ? (
          <div style={{ marginTop: "0.9rem" }} aria-live="polite">
            <div className="muted" style={{ marginBottom: "0.35rem" }}>
              Parsing resume ({uploadProgress}%)...
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${uploadProgress}%` }} />
            </div>
          </div>
        ) : null}

        {resumeDetail ? (
          <div style={{ marginTop: "1rem" }}>
            <div className="row-between" style={{ marginBottom: "0.75rem" }}>
              <div>
                <strong>Uploaded: </strong>
                <span>{resumeDetail.filename}</span>
              </div>
              <span
                className={`badge ${
                  resumeDetail.parse_confidence < 0.5 ? "badge-warning" : "badge-success"
                }`}
              >
                Parse Confidence: {Math.round(resumeDetail.parse_confidence * 100)}%
              </span>
            </div>

            {resumeDetail.low_confidence_warning || resumeDetail.parse_confidence < 0.6 ? (
              <div className="banner banner-warning" role="status">
                <strong>Review parsed fields: </strong>
                {resumeDetail.low_confidence_warning ||
                  "Please verify your extracted skills, projects, and experience below before starting."}
              </div>
            ) : null}

            <div className="field">
              <label htmlFor="profile-skills">Extracted Skills (comma separated)</label>
              <input
                id="profile-skills"
                className="input"
                value={skillsText}
                onChange={(e) => setSkillsText(e.target.value)}
              />
            </div>

            <div className="grid-2">
              <div className="field">
                <label htmlFor="project-0-name">Top Project Summary</label>
                {projects.length > 0 ? (
                  <>
                    <input
                      id="project-0-name"
                      className="input"
                      style={{ marginBottom: "0.4rem" }}
                      value={projects[0].name}
                      onChange={(e) => {
                        const copy = [...projects];
                        copy[0] = { ...copy[0], name: e.target.value };
                        setProjects(copy);
                      }}
                      aria-label="Primary project name"
                    />
                    <textarea
                      id="project-0-summary"
                      className="textarea"
                      value={projects[0].summary || ""}
                      onChange={(e) => {
                        const copy = [...projects];
                        copy[0] = { ...copy[0], summary: e.target.value };
                        setProjects(copy);
                      }}
                      aria-label="Primary project summary"
                    />
                  </>
                ) : (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setProjects([{ name: "Core Project", summary: "", tech: [] }])}
                  >
                    Add Project Entry
                  </button>
                )}
              </div>

              <div className="field">
                <label htmlFor="exp-0-company">Recent Experience</label>
                {experience.length > 0 ? (
                  <>
                    <input
                      id="exp-0-company"
                      className="input"
                      style={{ marginBottom: "0.4rem" }}
                      value={experience[0].company}
                      onChange={(e) => {
                        const copy = [...experience];
                        copy[0] = { ...copy[0], company: e.target.value };
                        setExperience(copy);
                      }}
                      aria-label="Company name"
                    />
                    <input
                      id="exp-0-title"
                      className="input"
                      value={experience[0].title}
                      onChange={(e) => {
                        const copy = [...experience];
                        copy[0] = { ...copy[0], title: e.target.value };
                        setExperience(copy);
                      }}
                      aria-label="Role title"
                    />
                  </>
                ) : (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() =>
                      setExperience([{ company: "Recent Organization", title: "Engineer", highlights: [] }])
                    }
                  >
                    Add Experience Entry
                  </button>
                )}
              </div>
            </div>

            <div className="row-between">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleSaveProfile}
                disabled={savingProfile}
              >
                {savingProfile ? "Saving..." : "Save Profile Edits"}
              </button>
              {saveMessage ? <span className="muted">{saveMessage}</span> : null}
            </div>
          </div>
        ) : null}
      </section>

      <section className="card" aria-labelledby="config-heading">
        <h2 id="config-heading" style={{ marginTop: 0 }}>2. Configure Interview Session</h2>
        <form onSubmit={handleStartInterview}>
          <div className="grid-2">
            <div className="field">
              <label htmlFor="role-select">Target Role</label>
              <select
                id="role-select"
                className="select"
                value={role}
                onChange={(e) => setRole(e.target.value)}
              >
                {(rolesQuery.data?.roles || []).map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.title}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="level-select">Seniority Level</label>
              <select
                id="level-select"
                className="select"
                value={level}
                onChange={(e) => setLevel(e.target.value as "junior" | "mid" | "senior")}
              >
                {(selectedRole?.levels || ["junior", "mid", "senior"]).map((lvl) => (
                  <option key={lvl} value={lvl}>
                    {lvl.charAt(0).toUpperCase() + lvl.slice(1)}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="mode-select">Answer Mode</label>
              <select
                id="mode-select"
                className="select"
                value={mode}
                onChange={(e) => setMode(e.target.value as "text" | "voice")}
              >
                <option value="text">Text Only (Confidence N/A)</option>
                <option value="voice">Voice (Auto-Speak, Timed Listen &amp; Auto-Submit)</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="question-count">Question Count ({numQuestions})</label>
              <input
                id="question-count"
                type="number"
                min={3}
                max={12}
                className="input"
                value={numQuestions}
                onChange={(e) => setNumQuestions(Math.min(12, Math.max(3, Number(e.target.value) || 3)))}
              />
            </div>
          </div>

          <div className="field">
            <label htmlFor="jd-text">Optional Job Description</label>
            <textarea
              id="jd-text"
              className="textarea"
              value={jdText}
              onChange={(e) => setJdText(e.target.value)}
              placeholder="Paste target job description requirements to tailor technical focus..."
              maxLength={6000}
            />
          </div>

          <button
            type="submit"
            className="btn btn-primary"
            disabled={!resumeDetail || starting || uploading}
          >
            {starting ? "Planning Interview Questions..." : "Start Interview"}
          </button>
        </form>
      </section>
    </div>
  );
}
