interface Props { emailDraft: string; }

export function EmailPreview({ emailDraft }: Props) {
  return (
    <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: 24, maxWidth: 480, marginTop: 16 }}>
      <h3 style={{ margin: "0 0 12px" }}>Email Draft</h3>
      <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit", fontSize: 14, color: "#374151" }}>
        {emailDraft || "No email draft generated."}
      </pre>
    </div>
  );
}
