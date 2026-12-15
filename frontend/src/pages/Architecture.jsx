import { useEffect, useState } from "react";
import { Network, Sigma, Calculator } from "lucide-react";
import Card from "../components/Card";
import ConceptCard from "../components/ConceptCard";
import LayerDiagram from "../components/LayerDiagram";
import { getModelInfo } from "../services/api";

export default function Architecture() {
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    getModelInfo()
      .then((res) => {
        if (res.success) setModelInfo(res.model_info);
      })
      .catch(() => {});
  }, []);

  return (
    <div className="space-y-8 max-w-4xl">
      <div>
        <h2 className="font-display text-2xl lg:text-3xl font-semibold text-[var(--color-text)]">
          Model Architecture
        </h2>
        <p className="text-[14px] text-[var(--color-text-muted)] mt-2 leading-relaxed max-w-2xl">
          How raw email text becomes a SPAM / HAM decision — from
          preprocessing, through TF-IDF feature extraction, to forward
          propagation through the neural network.
        </p>
      </div>

      {/* Live model info from backend */}
      {modelInfo && (
        <Card className="p-5 flex flex-wrap gap-x-8 gap-y-3">
          <InfoStat label="Input Features" value={modelInfo.input_features?.toLocaleString()} />
          <InfoStat label="Framework" value={modelInfo.framework} />
          <InfoStat label="TF-IDF Vocabulary" value={modelInfo.tfidf?.vocabulary_size?.toLocaleString()} />
          <InfoStat label="N-gram Range" value={`${modelInfo.tfidf?.ngram_range?.[0]}–${modelInfo.tfidf?.ngram_range?.[1]}`} />
        </Card>
      )}

      {/* Pipeline diagram */}
      <Card className="p-6 lg:p-8">
        <div className="flex items-center gap-2 mb-6">
          <Network className="w-5 h-5 text-indigo-300" />
          <h3 className="font-display text-[16px] font-semibold text-[var(--color-text)]">
            End-to-End Pipeline
          </h3>
        </div>
        <LayerDiagram />
      </Card>

      {/* Formulas */}
      <Card className="p-6 lg:p-8">
        <div className="flex items-center gap-2 mb-6">
          <Sigma className="w-5 h-5 text-cyan-300" />
          <h3 className="font-display text-[16px] font-semibold text-[var(--color-text)]">
            Key Formulas
          </h3>
        </div>
        <div className="space-y-6">
          <Formula
            name="Sigmoid Activation (Output Layer)"
            formula="σ(z) = 1 / (1 + e^(−z))"
            explanation="Squashes any real number z into a range between 0 and 1, so the network's output can be read directly as a probability of spam. Used only on the final neuron."
          />
          <Formula
            name="ReLU Activation (Hidden Layers)"
            formula="ReLU(x) = max(0, x)"
            explanation="Passes positive values through unchanged and zeroes out negative values. It's cheap to compute and helps deep networks learn faster than older activations like sigmoid in hidden layers, by avoiding vanishing gradients."
          />
          <Formula
            name="Binary Crossentropy Loss"
            formula="L = −[y·log(p) + (1−y)·log(1−p)]"
            explanation="Measures how far the predicted probability p is from the true label y (0 for ham, 1 for spam). The network's weights are adjusted during training to make this loss as small as possible across all training examples."
          />
        </div>
      </Card>

      {/* Concept glossary */}
      <div>
        <div className="flex items-center gap-2 mb-4">
          <Calculator className="w-5 h-5 text-amber-300" />
          <h3 className="font-display text-[16px] font-semibold text-[var(--color-text)]">
            Neural Network & ML Concepts
          </h3>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <ConceptCard term="What is a neural network?">
            A computing system loosely inspired by biological brains: layers
            of simple connected units ("neurons") that learn to map inputs
            (TF-IDF vectors) to outputs (spam probability) by adjusting
            internal weights based on labeled examples.
          </ConceptCard>
          <ConceptCard term="What is a neuron?">
            A single computational unit that takes weighted inputs, sums
            them with a bias term, and passes the result through an
            activation function to produce one output value.
          </ConceptCard>
          <ConceptCard term="What is an activation function?">
            A function applied to a neuron's weighted sum that introduces
            non-linearity. Without it, stacking layers would collapse into
            one big linear function, unable to learn complex patterns.
          </ConceptCard>
          <ConceptCard term="What is ReLU?">
            Rectified Linear Unit — outputs the input directly if it's
            positive, otherwise outputs zero. It's the most common hidden-layer
            activation in modern networks because it's simple and trains fast.
          </ConceptCard>
          <ConceptCard term="What is sigmoid?">
            An S-shaped function that maps any real number to (0, 1). Ideal
            for the output layer of a binary classifier, since its output
            can be interpreted directly as a probability.
          </ConceptCard>
          <ConceptCard term="What is backpropagation?">
            The algorithm used to train the network: it calculates how much
            each weight contributed to the prediction error (using the
            chain rule of calculus) and propagates that error backward
            through the layers to update every weight.
          </ConceptCard>
          <ConceptCard term="What is binary crossentropy?">
            The loss function used for two-class problems. It heavily
            penalizes confident wrong predictions (e.g. predicting 0.99
            spam for a ham email) and lightly penalizes predictions close
            to the true label.
          </ConceptCard>
          <ConceptCard term="What is the Adam optimizer?">
            An algorithm that updates the network's weights during
            training using gradient descent, but adapts the learning rate
            for each weight individually based on past gradients — usually
            converging faster and more reliably than plain gradient descent.
          </ConceptCard>
          <ConceptCard term="What is gradient descent?">
            An optimization method that repeatedly nudges each weight in
            the direction that most reduces the loss, using the gradient
            (slope) of the loss function with respect to that weight.
          </ConceptCard>
          <ConceptCard term="What is overfitting & dropout?">
            Overfitting is when a model memorizes training data instead of
            learning general patterns, hurting performance on new data.
            Dropout combats this by randomly "switching off" a fraction of
            neurons during each training step, forcing the network to not
            rely too heavily on any single neuron.
          </ConceptCard>
          <ConceptCard term="What is train-test split?">
            Dividing labeled data into a training set (used to fit the
            model) and a test set (held back, never seen during training)
            so that evaluation metrics reflect real-world generalization,
            not memorization.
          </ConceptCard>
          <ConceptCard term="Accuracy, Precision, Recall, F1">
            Accuracy is the percentage of all emails classified correctly.
            Precision is, of the emails flagged SPAM, how many really were
            spam. Recall is, of all actual spam emails, how many were
            caught. F1 is the harmonic mean of precision and recall —
            useful when both false positives and false negatives matter.
          </ConceptCard>
        </div>
      </div>
    </div>
  );
}

function InfoStat({ label, value }) {
  return (
    <div>
      <p className="text-[11px] text-[var(--color-text-faint)] uppercase tracking-wide">{label}</p>
      <p className="font-mono text-[15px] text-[var(--color-text)] mt-0.5">{value ?? "—"}</p>
    </div>
  );
}

function Formula({ name, formula, explanation }) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-[1fr_1.2fr] gap-4 items-start pb-6 border-b border-[var(--color-border)] last:border-0 last:pb-0">
      <div>
        <p className="text-[13px] font-medium text-[var(--color-text)] mb-2">{name}</p>
        <div className="inline-block px-4 py-2.5 rounded-lg bg-[var(--color-bg-elevated)] border border-[var(--color-border)] font-mono text-[15px] text-cyan-300">
          {formula}
        </div>
      </div>
      <p className="text-[13px] text-[var(--color-text-muted)] leading-relaxed">
        {explanation}
      </p>
    </div>
  );
}
