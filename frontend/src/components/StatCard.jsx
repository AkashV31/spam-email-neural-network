import Card from "./Card";

const ACCENTS = {
  indigo: { bg: "bg-indigo-500/12", text: "text-indigo-300", ring: "ring-indigo-500/20" },
  cyan: { bg: "bg-cyan-500/12", text: "text-cyan-300", ring: "ring-cyan-500/20" },
  spam: { bg: "bg-red-500/12", text: "text-red-300", ring: "ring-red-500/20" },
  ham: { bg: "bg-emerald-500/12", text: "text-emerald-300", ring: "ring-emerald-500/20" },
  amber: { bg: "bg-amber-500/12", text: "text-amber-300", ring: "ring-amber-500/20" },
};

export default function StatCard({ icon: Icon, label, value, sub, accent = "indigo" }) {
  const colors = ACCENTS[accent] || ACCENTS.indigo;
  return (
    <Card className="p-5">
      <div className="flex items-start justify-between">
        <div className="min-w-0">
          <p className="text-[13px] text-[var(--color-text-muted)] font-medium">{label}</p>
          <p className="font-display text-[28px] font-semibold text-[var(--color-text)] mt-1.5 leading-none">
            {value}
          </p>
          {sub && <p className="text-[12px] text-[var(--color-text-faint)] mt-2">{sub}</p>}
        </div>
        {Icon && (
          <div className={`shrink-0 w-10 h-10 rounded-xl ${colors.bg} ring-1 ${colors.ring} flex items-center justify-center`}>
            <Icon className={`w-5 h-5 ${colors.text}`} strokeWidth={2} />
          </div>
        )}
      </div>
    </Card>
  );
}
