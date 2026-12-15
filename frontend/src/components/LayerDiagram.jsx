import { ArrowDown } from "lucide-react";

const LAYERS = [
  {
    title: "Email Text",
    desc: "Raw subject + body, as typed by the user",
    tag: "Input",
    color: "border-[var(--color-border)]",
  },
  {
    title: "Text Preprocessing",
    desc: "Lowercase → remove URLs/emails → strip punctuation & digits → collapse whitespace",
    tag: "NLP",
    color: "border-cyan-500/30",
  },
  {
    title: "TF-IDF Vectorization",
    desc: "Text → 5,000-dimension numeric vector (unigrams + bigrams, fit on training data only)",
    tag: "Feature Extraction",
    color: "border-cyan-500/30",
  },
  {
    title: "Input Layer",
    desc: "5,000 input neurons — one per TF-IDF feature",
    tag: "5,000 units",
    color: "border-indigo-500/30",
  },
  {
    title: "Dense Layer 1",
    desc: "Fully connected layer, ReLU activation — learns combinations of word patterns",
    tag: "128 neurons · ReLU",
    color: "border-indigo-500/40",
  },
  {
    title: "Dense Layer 2",
    desc: "Fully connected layer, ReLU activation — refines higher-level features",
    tag: "64 neurons · ReLU",
    color: "border-indigo-500/40",
  },
  {
    title: "Dropout",
    desc: "Randomly disables 30% of neurons during training to reduce overfitting",
    tag: "Rate = 0.3",
    color: "border-amber-500/30",
  },
  {
    title: "Output Layer",
    desc: "Single neuron, Sigmoid activation — squashes output to a 0–1 spam probability",
    tag: "1 neuron · Sigmoid",
    color: "border-indigo-500/30",
  },
  {
    title: "Spam / Ham",
    desc: "Probability ≥ 0.5 → SPAM, otherwise → HAM",
    tag: "Output",
    color: "border-[var(--color-border)]",
  },
];

export default function LayerDiagram() {
  return (
    <div className="flex flex-col items-stretch max-w-md mx-auto">
      {LAYERS.map((layer, i) => (
        <div key={layer.title} className="flex flex-col items-center">
          <div
            className={`w-full bg-[var(--color-bg-elevated)] border ${layer.color} rounded-xl px-5 py-3.5 text-center`}
          >
            <p className="font-display text-[14px] font-semibold text-[var(--color-text)]">
              {layer.title}
            </p>
            <p className="text-[11px] text-[var(--color-text-muted)] mt-1 leading-snug">
              {layer.desc}
            </p>
            <span className="inline-block mt-2 px-2 py-0.5 rounded-full bg-indigo-500/10 text-[10px] font-mono text-indigo-300 border border-indigo-500/20">
              {layer.tag}
            </span>
          </div>
          {i < LAYERS.length - 1 && (
            <ArrowDown className="w-4 h-4 text-[var(--color-text-faint)] my-1.5 shrink-0" />
          )}
        </div>
      ))}
    </div>
  );
}
