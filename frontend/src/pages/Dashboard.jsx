import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Mail,
  ShieldAlert,
  ShieldCheck,
  Target,
  ScanSearch,
  ArrowRight,
  Activity,
  Clock,
  Trash2,
} from "lucide-react";
import {
  PieChart,
  Pie,
  Cell,
  ResponsiveContainer,
  Tooltip,
  Legend,
} from "recharts";
import Card from "../components/Card";
import StatCard from "../components/StatCard";
import { clearHistory, getHistory, getStats } from "../services/predictionHistory";
import { getMetrics } from "../services/api";

const PIE_COLORS = ["#f87171", "#34d399"];

function timeAgo(iso) {
  const diffMs = Date.now() - new Date(iso).getTime();
  const mins = Math.floor(diffMs / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

export default function Dashboard() {
  const [stats, setStats] = useState(() => getStats());
  const [recent, setRecent] = useState(() => getHistory().slice(0, 6));
  const [metrics, setMetrics] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(true);

  useEffect(() => {
    let active = true;
    getMetrics()
      .then((res) => {
        if (active && res.success && res.evaluated) {
          setMetrics(res.metrics);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setMetricsLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleClearHistory = () => {
    clearHistory();
    setStats(getStats());
    setRecent([]);
  };

  const pieData = [
    { name: "Spam", value: stats.spamCount },
    { name: "Ham", value: stats.hamCount },
  ];
  const hasData = stats.total > 0;

  const accuracyDisplay =
    metrics?.neural_network?.test_accuracy != null
      ? `${(metrics.neural_network.test_accuracy * 100).toFixed(2)}%`
      : metricsLoading
      ? "…"
      : "Not evaluated";

  return (
    <div className="space-y-6">
      {/* Hero */}
      <Card className="relative overflow-hidden p-6 lg:p-8 grid-backdrop">
        <div className="absolute inset-0 bg-gradient-to-br from-indigo-500/8 via-transparent to-cyan-500/6 pointer-events-none" />
        <div className="relative flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="max-w-xl">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/25 text-[12px] font-medium text-indigo-300 mb-3">
              <Activity className="w-3 h-3" />
              TF-IDF + MLP Classifier
            </span>
            <h2 className="font-display text-2xl lg:text-3xl font-semibold text-[var(--color-text)] leading-tight">
              Real-time spam detection, powered by a trained neural network.
            </h2>
            <p className="text-[14px] text-[var(--color-text-muted)] mt-3 leading-relaxed">
              Predictions are computed live by the TF-IDF + MLP neural network
              running on the local Flask backend.
            </p>
          </div>
          <Link
            to="/analyze"
            className="shrink-0 inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-indigo-500 hover:bg-indigo-400 text-white font-medium text-[14px] transition-colors"
          >
            <ScanSearch className="w-4 h-4" />
            Analyze an Email
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </Card>

      {/* Stat grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          icon={Mail}
          label="Emails Analyzed"
          value={stats.total}
          sub="This session, this browser"
          accent="indigo"
        />
        <StatCard
          icon={ShieldAlert}
          label="Spam Detected"
          value={stats.spamCount}
          sub={hasData ? `${((stats.spamCount / stats.total) * 100).toFixed(0)}% of analyzed emails` : "No emails analyzed yet"}
          accent="spam"
        />
        <StatCard
          icon={ShieldCheck}
          label="Ham Detected"
          value={stats.hamCount}
          sub={hasData ? `${((stats.hamCount / stats.total) * 100).toFixed(0)}% of analyzed emails` : "No emails analyzed yet"}
          accent="ham"
        />
        <StatCard
          icon={Target}
          label="Model Test Accuracy"
          value={accuracyDisplay}
          sub={metrics ? "Measured on held-out test set" : "Run train.py to generate"}
          accent="cyan"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        {/* Spam vs Ham chart */}
        <Card className="lg:col-span-2 p-6">
          <h3 className="font-display text-[15px] font-semibold text-[var(--color-text)] mb-1">
            Spam vs Ham
          </h3>
          <p className="text-[12px] text-[var(--color-text-muted)] mb-4">
            Breakdown of emails you've analyzed in this browser
          </p>
          {hasData ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={55}
                    outerRadius={80}
                    paddingAngle={4}
                    stroke="none"
                  >
                    {pieData.map((_, i) => (
                      <Cell key={i} fill={PIE_COLORS[i]} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      background: "#131c31",
                      border: "1px solid #22304a",
                      borderRadius: 10,
                      fontSize: 12,
                      color: "#e7ebf7",
                    }}
                  />
                  <Legend
                    verticalAlign="bottom"
                    iconType="circle"
                    wrapperStyle={{ fontSize: 12, color: "#8b96ae" }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-56 flex flex-col items-center justify-center text-center px-4">
              <Mail className="w-8 h-8 text-[var(--color-text-faint)] mb-2" />
              <p className="text-[13px] text-[var(--color-text-muted)]">
                No emails analyzed yet.
              </p>
              <Link
                to="/analyze"
                className="text-[13px] text-indigo-300 hover:text-indigo-200 mt-1 font-medium"
              >
                Analyze your first email →
              </Link>
            </div>
          )}
        </Card>

        {/* Recent predictions */}
        <Card className="lg:col-span-3 p-6">
          <div className="flex items-start justify-between gap-3 mb-4">
            <div>
              <h3 className="font-display text-[15px] font-semibold text-[var(--color-text)] mb-1">
                Recent Predictions
              </h3>
              <p className="text-[12px] text-[var(--color-text-muted)]">
                Latest results from the neural network
              </p>
            </div>
            {recent.length > 0 && (
              <button
                type="button"
                onClick={handleClearHistory}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-[var(--color-border)] text-[11px] font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] hover:border-indigo-500/40 transition-colors"
              >
                <Trash2 className="w-3 h-3" />
                Clear
              </button>
            )}
          </div>
          {recent.length > 0 ? (
            <ul className="space-y-2">
              {recent.map((r) => {
                const confidence =
                  r.confidence ??
                  (r.label === "SPAM" ? r.probability : 1 - r.probability);
                return (
                  <li
                    key={r.id}
                    className="flex items-center justify-between gap-3 px-3.5 py-3 rounded-xl bg-[var(--color-bg-elevated)] border border-[var(--color-border-soft)]"
                  >
                    <div className="min-w-0 flex-1">
                      <p className="text-[13px] text-[var(--color-text)] font-medium truncate">
                        {r.subject || "(no subject)"}
                      </p>
                      <p className="text-[11px] text-[var(--color-text-faint)] flex items-center gap-1 mt-0.5">
                        <Clock className="w-3 h-3" />
                        {timeAgo(r.timestamp)}
                      </p>
                    </div>
                    <span
                      className={`shrink-0 px-2.5 py-1 rounded-full text-[11px] font-semibold ${
                        r.label === "SPAM"
                          ? "bg-red-500/12 text-red-300 ring-1 ring-red-500/20"
                          : "bg-emerald-500/12 text-emerald-300 ring-1 ring-emerald-500/20"
                      }`}
                    >
                      {r.label} · {(confidence * 100).toFixed(0)}%
                    </span>
                  </li>
                );
              })}
            </ul>
          ) : (
            <div className="h-40 flex flex-col items-center justify-center text-center">
              <ScanSearch className="w-8 h-8 text-[var(--color-text-faint)] mb-2" />
              <p className="text-[13px] text-[var(--color-text-muted)]">
                Your prediction history will appear here.
              </p>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
