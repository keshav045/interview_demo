import createClient from "openapi-fetch";
import type { components, paths } from "./schema";
import { clearSession, loadSession } from "../lib/auth";

export type Schema<K extends keyof components["schemas"]> = components["schemas"][K];

export type TokenResponse = Schema<"TokenResponse">;
export type DeleteAccountResponse = Schema<"DeleteAccountResponse">;
export type ResumeDetailResponse = Schema<"ResumeDetailResponse">;
export type ResumeProfile = Schema<"ResumeProfile">;
export type Project = Schema<"Project">;
export type Experience = Schema<"Experience">;
export type RoleOption = Schema<"RoleOption">;
export type RolesListResponse = Schema<"RolesListResponse">;
export type PrivacyInfoResponse = Schema<"PrivacyInfoResponse">;
export type InterviewCreateRequest = Schema<"InterviewCreateRequest">;
export type InterviewCreateResponse = Schema<"InterviewCreateResponse">;
export type InterviewStatusResponse = Schema<"InterviewStatusResponse">;
export type InterviewFinishResponse = Schema<"InterviewFinishResponse">;
export type InterviewHistoryResponse = Schema<"InterviewHistoryResponse">;
export type InterviewHistoryItem = Schema<"InterviewHistoryItem">;
export type QuestionOut = Schema<"QuestionOut">;
export type AnswerSubmitRequest = Schema<"AnswerSubmitRequest">;
export type AnswerSubmitResponse = Schema<"AnswerSubmitResponse">;
export type AudioTranscriptResponse = Schema<"AudioTranscriptResponse">;
export type ReportPayload = Schema<"ReportPayload">;
export type ReportPendingResponse = Schema<"ReportPendingResponse">;

const rawApiBase = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/$/, "");
export const API_BASE_URL =
  rawApiBase && !/^https?:\/\//i.test(rawApiBase) ? `https://${rawApiBase}` : rawApiBase;

export class ApiRequestError extends Error {
  status: number;
  code: string;
  requestId?: string;

  constructor(status: number, code: string, message: string, requestId?: string) {
    super(message);
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export const apiClient = createClient<paths>({
  baseUrl: API_BASE_URL,
});

function authHeaders(): Record<string, string> {
  const session = loadSession();
  return session?.token ? { Authorization: `Bearer ${session.token}` } : {};
}

async function parseError(res: Response): Promise<ApiRequestError> {
  let code = `HTTP_${res.status}`;
  let message = res.statusText || "Request failed";
  let requestId: string | undefined;
  try {
    const body = (await res.json()) as {
      error?: { code?: string; message?: string; request_id?: string };
      detail?: string;
    };
    if (body?.error) {
      code = body.error.code || code;
      message = body.error.message || message;
      requestId = body.error.request_id;
    } else if (typeof body?.detail === "string") {
      message = body.detail;
    }
  } catch {
    // keep status fallback
  }
  if (res.status === 401) {
    clearSession();
  }
  return new ApiRequestError(res.status, code, message, requestId);
}

export const api = {
  async register(email: string, password: string): Promise<TokenResponse> {
    const { data, error, response } = await apiClient.POST("/api/v1/auth/register", {
      body: { email, password },
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async login(email: string, password: string): Promise<TokenResponse> {
    const { data, error, response } = await apiClient.POST("/api/v1/auth/login", {
      body: { email, password },
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async guest(): Promise<TokenResponse> {
    const { data, error, response } = await apiClient.POST("/api/v1/auth/guest");
    if (error || !data) throw await parseError(response);
    return data;
  },

  async deleteAccount(): Promise<DeleteAccountResponse> {
    const { data, error, response } = await apiClient.DELETE("/api/v1/auth/account", {
      headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async getRoles(): Promise<RolesListResponse> {
    const { data, error, response } = await apiClient.GET("/api/v1/meta/roles");
    if (error || !data) throw await parseError(response);
    return data;
  },

  async getPrivacyInfo(): Promise<PrivacyInfoResponse> {
    const { data, error, response } = await apiClient.GET("/api/v1/meta/privacy");
    if (error || !data) throw await parseError(response);
    return data;
  },

  uploadResume(
    file: File,
    cloudConsent: boolean,
    onProgress?: (pct: number) => void
  ): Promise<ResumeDetailResponse> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE_URL}/api/v1/resumes`);
      const headers = authHeaders();
      Object.entries(headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));

      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable && onProgress) {
          onProgress(Math.round((evt.loaded / evt.total) * 100));
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText) as ResumeDetailResponse);
        } else {
          let code = `HTTP_${xhr.status}`;
          let msg = xhr.statusText || "Resume upload failed";
          let reqId: string | undefined;
          try {
            const body = JSON.parse(xhr.responseText) as {
              error?: { code?: string; message?: string; request_id?: string };
            };
            code = body.error?.code || code;
            msg = body.error?.message || msg;
            reqId = body.error?.request_id;
          } catch {
            // ignore
          }
          if (xhr.status === 401) clearSession();
          reject(new ApiRequestError(xhr.status, code, msg, reqId));
        }
      };
      xhr.onerror = () => reject(new ApiRequestError(0, "NETWORK_ERROR", "Network error uploading resume."));

      const form = new FormData();
      form.append("file", file);
      form.append("cloud_consent", String(cloudConsent));
      xhr.send(form);
    });
  },

  async updateResumeProfile(resumeId: string, profile: ResumeProfile): Promise<ResumeDetailResponse> {
    const { data, error, response } = await apiClient.PUT("/api/v1/resumes/{resume_id}/profile", {
      params: { path: { resume_id: resumeId } },
      body: profile,
      headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async createInterview(req: InterviewCreateRequest): Promise<InterviewCreateResponse> {
    const { data, error, response } = await apiClient.POST("/api/v1/interviews", {
      body: req,
      headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async getInterview(interviewId: string): Promise<InterviewStatusResponse> {
    const { data, error, response } = await apiClient.GET("/api/v1/interviews/{interview_id}", {
      params: { path: { interview_id: interviewId } },
      headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async connectVoice(interviewId: string): Promise<Schema<"VoiceConnection">> {
    const { data, error, response } = await apiClient.POST("/api/v1/interviews/{interview_id}/voice", {
      params: { path: { interview_id: interviewId } }, headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async submitAnswer(interviewId: string, body: AnswerSubmitRequest): Promise<AnswerSubmitResponse> {
    const { data, error, response } = await apiClient.POST("/api/v1/interviews/{interview_id}/answers", {
      params: { path: { interview_id: interviewId } },
      body,
      headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async fetchQuestionAudio(
    interviewId: string,
    questionId: string
  ): Promise<{ ok: true; blob: Blob } | { ok: false; status: number; message: string }> {
    const res = await fetch(
      `${API_BASE_URL}/api/v1/interviews/${encodeURIComponent(interviewId)}/questions/${encodeURIComponent(questionId)}/audio`,
      { headers: authHeaders() }
    );
    if (res.ok) {
      return { ok: true, blob: await res.blob() };
    }
    let msg = "Piper local TTS is unavailable; using browser SpeechSynthesis fallback.";
    try {
      const payload = (await res.json()) as { error?: { message?: string } };
      if (payload.error?.message) msg = payload.error.message;
    } catch {
      // ignore invalid JSON body
    }
    if (res.status === 401) clearSession();
    return { ok: false, status: res.status, message: msg };
  },

  async uploadAudio(
    interviewId: string,
    questionId: string,
    blob: Blob,
    keepAudio: boolean
  ): Promise<AudioTranscriptResponse> {
    const form = new FormData();
    form.append("question_id", questionId);
    form.append("keep_audio", String(keepAudio));
    form.append("file", blob, "answer.webm");

    const res = await fetch(`${API_BASE_URL}/api/v1/interviews/${encodeURIComponent(interviewId)}/audio`, {
      method: "POST",
      headers: authHeaders(),
      body: form,
    });
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as AudioTranscriptResponse;
  },

  async finishInterview(interviewId: string): Promise<InterviewFinishResponse> {
    const { data, error, response } = await apiClient.POST("/api/v1/interviews/{interview_id}/finish", {
      params: { path: { interview_id: interviewId } },
      headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async listInterviews(page = 1, pageSize = 20): Promise<InterviewHistoryResponse> {
    const { data, error, response } = await apiClient.GET("/api/v1/interviews", {
      params: { query: { page, page_size: pageSize } },
      headers: authHeaders(),
    });
    if (error || !data) throw await parseError(response);
    return data;
  },

  async deleteInterview(interviewId: string): Promise<void> {
    const res = await fetch(`${API_BASE_URL}/api/v1/interviews/${encodeURIComponent(interviewId)}`, {
      method: "DELETE",
      headers: authHeaders(),
    });
    if (!res.ok) throw await parseError(res);
  },

  async getReport(
    interviewId: string
  ): Promise<{ ready: true; report: ReportPayload } | { ready: false; pending: ReportPendingResponse }> {
    const res = await fetch(`${API_BASE_URL}/api/v1/interviews/${encodeURIComponent(interviewId)}/report`, {
      headers: authHeaders(),
    });
    if (res.status === 202) {
      return { ready: false, pending: (await res.json()) as ReportPendingResponse };
    }
    if (!res.ok) throw await parseError(res);
    return { ready: true, report: (await res.json()) as ReportPayload };
  },

  async retryEvaluation(interviewId: string): Promise<void> {
    const response = await fetch(`${API_BASE_URL}/api/v1/interviews/${encodeURIComponent(interviewId)}/retry-evaluation`, {
      method: "POST", headers: authHeaders(),
    });
    if (!response.ok) throw await parseError(response);
  },

  async downloadReportPdf(interviewId: string): Promise<Blob> {
    const res = await fetch(`${API_BASE_URL}/api/v1/interviews/${encodeURIComponent(interviewId)}/report.pdf`, {
      headers: authHeaders(),
    });
    if (!res.ok) throw await parseError(res);
    return await res.blob();
  },
};
