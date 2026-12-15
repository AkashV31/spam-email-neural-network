import { useEffect, useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar,
} from "recharts";
import { AlertTriangle, Loader2, Award, TrendingUp } from "lucide-react";
import Card from "../components/Card";
import { getMetrics } from "../services/api";

const tooltipStyle = {
  background: "#131c31",
  border: "1px solid #22304a",
  borderRadius: 10,
  fontSize: 12,
  color: "#e7ebf7",
};

function MetricPill({ label, value, accent = "indigo" }) {
  const colors = {
    indigo: "text-indigo-300 bg-indigo-500/10 ring-indigo-500/20",
    cyan: "text-cyan-300 bg-cyan-500/10 ring-cyan-500/20",
    ham: "text-emerald-300 bg-emerald-500/10 ring-emerald-500/20",
    amber: "text-amber-300 bg-amber-500/10 ring-amber-500/20",
  }[accent];
  return (
    <div className={`rounded-xl px-4 py-3.5 ring-1 ${colors}`}>
      <p className="text-[11px] font-medium opacity-80">{label}</p>
      <p className="font-display text-[22px] font-semibold mt-1">{value}</p>
    </div>
  );
}

export default function Evaluation() {
  const [state, setState] = useState({ loading: true, evaluated: false, metrics: null, error: null });

  useEffect(() => {
    getMetrics()
      .then((res) => {
        if (res.success && res.evaluated) {
          setState({ loading: false, evaluated: true, metrics: res.metrics, error: null });
        } else {
          setState({ loading: false, evaluated: false, metrics: null, error: res.message });
        }
      })
      .catch((err) => {
        setState({ loading: false, evaluated: false, metrics: null, error: err.message });
      });
  }, []);

  if (state.loading) {
    return (
      <div className="flex flex-col items-center justify-center py-24 text-[var(--color-text-muted)]">
        <Loader2 className="w-6 h-6 animate-spin mb-3" />
        <p className="text-[14px]">Loading evaluation metrics from backend...</p>
      </div>
    );
  }

  if (!state.evaluated) {
    return (
      <div className="max-w-2xl">
        <h2 className="font-display text-2xl font-semibold text-[var(--color-text)] mb-6">
          Model Evaluation
        </h2>
        <Card className="p-8 text-center">
          <AlertTriangle className="w-10 h-10 text-amber-400 mx-auto mb-4" />
          <h3 className="font-display text-[17px] font-semibold text-[var(--color-text)] mb-2">
            Not evaluated yet
          </h3>
          <p className="text-[13px] text-[var(--color-text-muted)] leading-relaxed max-w-md mx-auto">
            {state.error ||
              "No evaluation results were found. Train the model first by running:"}
          </p>
          <code className="inline-block mt-4 px-4 py-2 rounded-lg bg-[var(--color-bg-elevated)] border border-[var(--color-border)] text-[13px] font-mono text-cyan-300">
            cd backend && python train.py
          </code>
        </Card>
      </div>
    );
  }

  const m = state.metrics;
  const nn = m.neural_network;
  const cm = nn.confusion_matrix; // [[TN, FP], [FN, TP]]
  const [[tn, fp], [fn, tp]] = cm;

  const historyData = (m.history?.loss ?? []).map((_, i) => ({
    epoch: i + 1,
    trainLoss: m.history.loss[i],
    valLoss: m.history.val_loss[i],
    trainAcc: m.history.accuracy[i],
    valAcc: m.history.val_accuracy[i],
  }));

  const comparisonData = [
    ...(m.baseline_models?.naive_bayes
      ? [
          {
            name: "Naive Bayes",
            accuracy: m.baseline_models.naive_bayes.accuracy * 100,
            f1: m.baseline_models.naive_bayes.f1_score * 100,
          },
        ]
      : []),
    ...(m.baseline_models?.logistic_regression
      ? [
          {
            name: "Logistic Reg.",
            accuracy: m.baseline_models.logistic_regression.accuracy * 100,
            f1: m.baseline_models.logistic_regression.f1_score * 100,
          },
        ]
      : []),
    {
      name: "MLP (Neural Net)",
      accuracy: nn.test_accuracy * 100,
      f1: nn.test_f1_score * 100,
    },
  ];

  return (
    <div className="space-y-6 max-w-5xl">
      <div>
        <h2 className="font-display text-2xl lg:text-3xl font-semibold text-[var(--color-text)]">
          Model Evaluation
        </h2>
        <p className="text-[14px] text-[var(--color-text-muted)] mt-2">
          Metrics computed on {m.dataset.test_size.toLocaleString()} held-out test emails
          the model never saw during training. Dataset: {m.dataset.name}.
        </p>
      </div>

      {/* Metric pills */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <MetricPill label="Accuracy" value={`${(nn.test_accuracy * 100).toFixed(2)}%`} accent="indigo" />
        <MetricPill label="Precision" value={`${(nn.test_precision * 100).toFixed(2)}%`} accent="cyan" />
        <MetricPill label="Recall" value={`${(nn.test_recall * 100).toFixed(2)}%`} accent="ham" />
        <MetricPill label="F1-Score" value={`${(nn.test_f1_score * 100).toFixed(2)}%`} accent="amber" />
        <MetricPill label="ROC-AUC" value={nn.test_roc_auc.toFixed(4)} accent="indigo" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Confusion matrix */}
        <Card className="p-6">
          <h3 className="font-display text-[15px] font-semibold text-[var(--color-text)] mb-1">
            Confusion Matrix
          </h3>
          <p className="text-[12px] text-[var(--color-text-muted)] mb-4">Test set predictions</p>
          <div className="grid grid-cols-2 gap-2.5 max-w-xs">
            <ConfusionCell label="True Negative (Ham → Ham)" value={tn} accent="ham" />
            <ConfusionCell label="False Positive (Ham → Spam)" value={fp} accent="amber" />
            <ConfusionCell label="False Negative (Spam → Ham)" value={fn} accent="amber" />
            <ConfusionCell label="True Positive (Spam → Spam)" value={tp} accent="ham" />
          </div>
        </Card>

        {/* Baseline comparison */}
        <Card className="p-6">
          <div className="flex items-center gap-2 mb-1">
            <Award className="w-4 h-4 text-indigo-300" />
            <h3 className="font-display text-[15px] font-semibold text-[var(--color-text)]">
              Baseline Comparison
            </h3>
          </div>
          <p className="text-[12px] text-[var(--color-text-muted)] mb-4">
            Classical ML vs the neural network, same TF-IDF features
          </p>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} barGap={6}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1a2438" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: "#8b96ae", fontSize: 11 }} axisLine={{ stroke: "#22304a" }} tickLine={false} />
                <YAxis
                  domain={[(dataMin) => Math.max(0, Math.floor(dataMin - 5)), 100]}
                  tick={{ fill: "#8b96ae", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipStyle}
                  formatter={(v) => (typeof v === "number" ? `${v.toFixed(2)}%` : v)}
                />
                <Legend wrapperStyle={{ fontSize: 12, color: "#8b96ae" }} />
                <Bar dataKey="accuracy" name="Accuracy %" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1" name="F1 %" fill="#22d3ee" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* Accuracy curve */}
        <Card className="p-6">
          <div className="flex items-center gap-2 mb-1">
            <TrendingUp className="w-4 h-4 text-emerald-300" />
            <h3 className="font-display text-[15px] font-semibold text-[var(--color-text)]">
              Training vs Validation Accuracy
            </h3>
          </div>
          <p className="text-[12px] text-[var(--color-text-muted)] mb-4">
            {nn.epochs_run} epochs (early stopping{" "}
            {nn.epochs_run < nn.epochs_configured ? "triggered" : "not triggered"})
          </p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={historyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1a2438" />
                <XAxis dataKey="epoch" tick={{ fill: "#8b96ae", fontSize: 11 }} axisLine={{ stroke: "#22304a" }} tickLine={false} />
                <YAxis tick={{ fill: "#8b96ae", fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 1]} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 12, color: "#8b96ae" }} />
                <Line type="monotone" dataKey="trainAcc" name="Train" stroke="#6366f1" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valAcc" name="Validation" stroke="#22d3ee" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* Loss curve */}
        <Card className="p-6">
          <div className="flex items-center gap-2 mb-1">
            <TrendingUp className="w-4 h-4 text-red-300 rotate-180" />
            <h3 className="font-display text-[15px] font-semibold text-[var(--color-text)]">
              Training vs Validation Loss
            </h3>
          </div>
          <p className="text-[12px] text-[var(--color-text-muted)] mb-4">Binary crossentropy loss</p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={historyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1a2438" />
                <XAxis dataKey="epoch" tick={{ fill: "#8b96ae", fontSize: 11 }} axisLine={{ stroke: "#22304a" }} tickLine={false} />
                <YAxis tick={{ fill: "#8b96ae", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: 12, color: "#8b96ae" }} />
                <Line type="monotone" dataKey="trainLoss" name="Train" stroke="#6366f1" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valLoss" name="Validation" stroke="#f87171" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card className="p-5">
        <p className="text-[12px] text-[var(--color-text-faint)] leading-relaxed">
          Trained on {m.dataset.train_size.toLocaleString()} emails, evaluated on{" "}
          {m.dataset.test_size.toLocaleString()} held-out emails ({m.dataset.name}). TF-IDF
          vocabulary size: {m.tfidf.vocabulary_size.toLocaleString()} features
          (max {m.tfidf.max_features.toLocaleString()}, n-grams {m.tfidf.ngram_range.join("–")}).
          Generated at {new Date(m.generated_at).toLocaleString()}.
        </p>
      </Card>
    </div>
  );
}

function ConfusionCell({ label, value, accent }) {
  const colors = accent === "ham" ? "bg-emerald-500/10 ring-emerald-500/20 text-emerald-300" : "bg-amber-500/10 ring-amber-500/20 text-amber-300";
  return (
    <div className={`rounded-xl px-4 py-4 ring-1 ${colors} text-center`}>
      <p className="font-display text-2xl font-bold">{value}</p>
      <p className="text-[10px] mt-1 opacity-90 leading-tight">{label}</p>
    </div>
  );
}
