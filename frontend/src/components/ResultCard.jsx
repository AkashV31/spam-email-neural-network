import { ShieldAlert, ShieldCheck, RotateCcw, Info } from "lucide-react";

export default function ResultCard({ result, onReset }) {
  if (!result) return null;

  const isSpam = result.label === "SPAM";
  const confidence =
    result.confidence ?? (isSpam ? result.probability : 1 - result.probability);
  const pct = Math.round(confidence * 100);

  return (
    <div className="glass rounded-2xl p-6 lg:p-7 animate-fade-in-up">
      <div className="flex flex-col sm:flex-row sm:items-center gap-5 sm:gap-6">
        <div
          className={`shrink-0 w-16 h-16 rounded-2xl flex items-center justify-center ring-1 ${
            isSpam
              ? "bg-red-500/12 ring-red-500/25"
              : "bg-emerald-500/12 ring-emerald-500/25"
          }`}
        >
          {isSpam ? (
            <ShieldAlert className="w-8 h-8 text-red-400" strokeWidth={1.75} />
          ) : (
            <ShieldCheck className="w-8 h-8 text-emerald-400" strokeWidth={1.75} />
          )}
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <h3
              className={`font-display text-2xl font-bold ${
                isSpam ? "text-red-400" : "text-emerald-400"
              }`}
            >
              {isSpam ? "SPAM" : "HAM (Legitimate)"}
            </h3>
            <span className="text-[13px] text-[var(--color-text-muted)] font-mono">
              {pct}% confidence
            </span>
          </div>
          <p className="text-[13px] text-[var(--color-text-muted)] mt-1.5 leading-relaxed">
            The model's raw sigmoid output was{" "}
            <span className="font-mono text-[var(--color-text)]">
              {(result.probability ?? 0).toFixed(4)}
            </span>{" "}
            (probability of spam). Predicted via a forward pass through{" "}
            <span className="text-[var(--color-text)]">{result.model}</span>.
          </p>
        </div>

        <button
          type="button"
          onClick={onReset}
          className="shrink-0 inline-flex items-center gap-2 px-4 py-2.5 rounded-xl border border-[var(--color-border)] text-[13px] font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] hover:border-indigo-500/40 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Analyze another
        </button>
      </div>

      {/* Confidence bar */}
      <div className="mt-5">
        <div className="flex justify-between text-[11px] text-[var(--color-text-faint)] mb-1.5">
          <span>HAM</span>
          <span>SPAM</span>
        </div>
        <div className="h-2.5 rounded-full bg-[var(--color-bg-elevated)] overflow-hidden ring-1 ring-[var(--color-border-soft)]">
          <div
            className={`h-full rounded-full transition-all duration-700 ${
              isSpam
                ? "bg-gradient-to-r from-red-500/60 to-red-400"
                : "bg-gradient-to-r from-emerald-400 to-emerald-500/60"
            }`}
            style={{
              width: `${(confidence * 100).toFixed(1)}%`,
              marginLeft: isSpam ? "auto" : 0,
            }}
          />
        </div>
      </div>

      {/* Top TF-IDF terms */}
      {result.top_terms?.length > 0 && (
        <div className="mt-6 pt-5 border-t border-[var(--color-border)]">
          <p className="text-[13px] font-medium text-[var(--color-text)] mb-2.5">
            Words the model weighted most in this email
          </p>
          <div className="flex flex-wrap gap-2">
            {result.top_terms.map((t) => (
              <span
                key={t.term}
                className="px-2.5 py-1 rounded-lg bg-[var(--color-bg-elevated)] border border-[var(--color-border-soft)] text-[12px] font-mono text-[var(--color-text-muted)]"
                title={`TF-IDF weight: ${t.weight}`}
              >
                {t.term}
              </span>
            ))}
          </div>
          <p className="flex items-start gap-1.5 text-[11px] text-[var(--color-text-faint)] mt-3 leading-relaxed">
            <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            {result.explanation_note}
          </p>
        </div>
      )}
    </div>
  );
}
