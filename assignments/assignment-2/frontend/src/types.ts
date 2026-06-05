export interface EvaluationResult {
  candidate_name: string;
  seniority: "junior" | "mid" | "senior" | "executive";
  skills_score: number;
  experience_score: number;
  education_score: number;
  public_signals_score: number;
  final_score: number;
  recommendation: "advance" | "reject" | "borderline";
  email_draft: string;
  audit_trail: Array<{ node: string; verdict: string; duration_ms: number; timestamp: string }>;
}
