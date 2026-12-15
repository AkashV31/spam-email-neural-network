import { useState } from "react";
import { ScanSearch, Eraser, Loader2, AlertTriangle, Sparkles } from "lucide-react";
import Card from "../components/Card";
import ResultCard from "../components/ResultCard";
import { predictEmail } from "../services/api";
import { addToHistory } from "../services/predictionHistory";

const EXAMPLES = [
  {
    label: "Example: Spam",
    subject: "Congratulations! You won a prize",
    body: "You have been selected to receive a reward. Click here to claim your prize now! This offer is valid for a limited time only, act fast and don't miss out on this guaranteed winner opportunity.",
  },
  {
    label: "Example: Legitimate",
    subject: "Meeting tomorrow",
    body: "Hi, please find the meeting agenda attached. Let's discuss the project tomorrow at 10am in the conference room. Let me know if that time doesn't work for you.",
  },
];

const MAX_BODY_LENGTH = 5000;

export default function Analyze() {
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const isEmpty = !subject.trim() && !body.trim();

  const handleAnalyze = async () => {
    setError(null);

    if (isEmpty) {
      setError("Please enter a subject or body before analyzing.");
      return;
    }

    setLoading(true);
    setResult(null);
    try {
      const res = await predictEmail(subject, body);
      if (res.success) {
        setResult(res);
        addToHistory({
          subject: subject.trim() || "(no subject)",
          label: res.label,
          probability: res.probability,
          confidence: res.confidence,
        });
      } else {
        setError(res.error || "The model could not process this email.");
      }
    } catch (err) {
      setError(
        err.message ||
          "Could not reach the backend API. Make sure the Flask server is running on port 5000."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setSubject("");
    setBody("");
    setResult(null);
    setError(null);
  };

  const loadExample = (ex) => {
    setSubject(ex.subject);
    setBody(ex.body);
    setResult(null);
    setError(null);
  };

  return (
    <div className="max-w-3xl">
      <div className="mb-7">
        <h2 className="font-display text-2xl lg:text-3xl font-semibold text-[var(--color-text)]">
          Analyze an Email
        </h2>
        <p className="text-[14px] text-[var(--color-text-muted)] mt-2 leading-relaxed max-w-xl">
          Paste in an email's subject and body. The text is cleaned, converted
          into a TF-IDF vector, and passed through a trained Multi-Layer
          Perceptron neural network that outputs a spam probability via a
          sigmoid activation.
        </p>
      </div>

      {/* Example buttons */}
      <div className="flex flex-wrap gap-2 mb-5">
        {EXAMPLES.map((ex) => (
          <button
            key={ex.label}
            type="button"
            onClick={() => loadExample(ex)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--color-border)] text-[12px] font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] hover:border-indigo-500/40 transition-colors"
          >
            <Sparkles className="w-3 h-3" />
            {ex.label}
          </button>
        ))}
      </div>

      <Card className="p-6">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleAnalyze();
          }}
          className="space-y-4"
        >
          <div>
            <label
              htmlFor="email-subject"
              className="block text-[13px] font-medium text-[var(--color-text)] mb-1.5"
            >
              Email Subject
            </label>
            <input
              id="email-subject"
              type="text"
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
              placeholder="e.g. Congratulations! You won a prize"
              className="w-full px-4 py-2.5 rounded-xl bg-[var(--color-bg-elevated)] border border-[var(--color-border)] text-[14px] text-[var(--color-text)] placeholder:text-[var(--color-text-faint)] focus:outline-none focus:border-indigo-500/50 transition-colors"
            />
          </div>

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label
                htmlFor="email-body"
                className="block text-[13px] font-medium text-[var(--color-text)]"
              >
                Email Body
              </label>
              <span
                className={`text-[11px] font-mono ${
                  body.length >= MAX_BODY_LENGTH
                    ? "text-amber-400"
                    : "text-[var(--color-text-faint)]"
                }`}
              >
                {body.length.toLocaleString()} / {MAX_BODY_LENGTH.toLocaleString()}
              </span>
            </div>
            <textarea
              id="email-body"
              value={body}
              onChange={(e) => setBody(e.target.value.slice(0, MAX_BODY_LENGTH))}
              placeholder="Paste the full email body here..."
              rows={9}
              className="w-full px-4 py-3 rounded-xl bg-[var(--color-bg-elevated)] border border-[var(--color-border)] text-[14px] text-[var(--color-text)] placeholder:text-[var(--color-text-faint)] focus:outline-none focus:border-indigo-500/50 transition-colors resize-y leading-relaxed"
            />
          </div>

          {error && (
            <div className="flex items-start gap-2.5 px-4 py-3 rounded-xl bg-red-500/8 border border-red-500/25 text-[13px] text-red-300">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex items-center gap-3 pt-1">
            <button
              type="submit"
              disabled={loading || isEmpty}
              className="inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-indigo-500 hover:bg-indigo-400 disabled:bg-indigo-500/30 disabled:cursor-not-allowed text-white font-medium text-[14px] transition-colors"
            >
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Running neural network...
                </>
              ) : (
                <>
                  <ScanSearch className="w-4 h-4" />
                  Analyze Email
                </>
              )}
            </button>
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex items-center gap-2 px-4 py-3 rounded-xl border border-[var(--color-border)] text-[13px] font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] transition-colors"
            >
              <Eraser className="w-3.5 h-3.5" />
              Clear
            </button>
          </div>
        </form>
      </Card>

      {result && (
        <div className="mt-6">
          <ResultCard result={result} onReset={handleClear} />
        </div>
      )}
    </div>
  );
}
