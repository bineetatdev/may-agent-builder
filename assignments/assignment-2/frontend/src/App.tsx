import { useState } from "react";
import type { EvaluationResult } from "./types";
import { Scorecard } from "./components/Scorecard";
import { EmailPreview } from "./components/EmailPreview";

const API = "http://localhost:8000";

export default function App() {
  const [resume, setResume] = useState<File | null>(null);
  const [jdText, setJdText] = useState("");
  const [result, setResult] = useState<EvaluationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [graphUrl] = useState(`${API}/graph?t=${Date.now()}`);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!resume || !jdText) return;
    setLoading(true);
    setError(null);
    const fd = new FormData();
    fd.append("resume", resume);
    fd.append("jd_text", jdText);
    try {
      const res = await fetch(`${API}/evaluate`, { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", maxWidth: 960, margin: "0 auto", padding: 32 }}>
      <h1>HireGraph</h1>
      <img src={graphUrl} alt="LangGraph diagram" style={{ maxWidth: "100%", marginBottom: 24, border: "1px solid #e5e7eb", borderRadius: 8 }} />
      <form onSubmit={submit} style={{ display: "flex", flexDirection: "column", gap: 16, maxWidth: 480 }}>
        <label>
          Resume (PDF or TXT)
          <input type="file" accept=".pdf,.txt" onChange={e => setResume(e.target.files?.[0] ?? null)} style={{ display: "block", marginTop: 4 }} />
        </label>
        <label>
          Job Description
          <textarea
            rows={8}
            style={{ display: "block", width: "100%", marginTop: 4, padding: 8, borderRadius: 4, border: "1px solid #d1d5db" }}
            value={jdText}
            onChange={e => setJdText(e.target.value)}
            placeholder="Paste the job description here..."
          />
        </label>
        <button type="submit" disabled={loading} style={{ padding: "10px 24px", background: "#6366f1", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}>
          {loading ? "Evaluating..." : "Evaluate Candidate"}
        </button>
      </form>
      {error && <p style={{ color: "red" }}>{error}</p>}
      {result && (
        <div style={{ marginTop: 32 }}>
          <Scorecard result={result} />
          <EmailPreview emailDraft={result.email_draft} />
        </div>
      )}
    </div>
  );
}
