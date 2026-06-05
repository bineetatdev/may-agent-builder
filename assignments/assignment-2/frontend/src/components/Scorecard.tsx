import type { EvaluationResult } from "../types";

interface Props { result: EvaluationResult; }

const BADGE_COLORS: Record<string, string> = {
  advance: "#22c55e",
  reject: "#ef4444",
  borderline: "#f59e0b",
};

function ScoreBar({ label, score }: { label: string; score: number }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <span>{label}</span>
        <span>{score.toFixed(1)} / 10</span>
      </div>
      <div style={{ background: "#e5e7eb", borderRadius: 4, height: 8, marginTop: 4 }}>
        <div style={{ width: `${score * 10}%`, background: "#6366f1", height: 8, borderRadius: 4 }} />
      </div>
    </div>
  );
}

export function Scorecard({ result }: Props) {
  const badgeColor = BADGE_COLORS[result.recommendation] ?? "#6b7280";
  return (
    <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: 24, maxWidth: 480 }}>
      <h2 style={{ margin: "0 0 4px" }}>{result.candidate_name}</h2>
      <p style={{ color: "#6b7280", margin: "0 0 16px" }}>
        Seniority: <strong>{result.seniority}</strong> &nbsp;|&nbsp; Score: <strong>{result.final_score.toFixed(1)}</strong>
      </p>
      <span style={{ background: badgeColor, color: "#fff", borderRadius: 4, padding: "4px 12px", fontWeight: 600 }}>
        {result.recommendation.toUpperCase()}
      </span>
      <div style={{ marginTop: 24 }}>
        <ScoreBar label="Skills Match" score={result.skills_score} />
        <ScoreBar label="Experience" score={result.experience_score} />
        <ScoreBar label="Education" score={result.education_score} />
        <ScoreBar label="Public Signals" score={result.public_signals_score} />
      </div>
    </div>
  );
}
