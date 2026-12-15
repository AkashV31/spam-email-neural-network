import {
  Target,
  ListChecks,
  Layers,
  Database,
  Server,
  Rocket,
} from "lucide-react";
import Card from "../components/Card";

function Section({ icon: Icon, title, children }) {
  return (
    <Card className="p-6 lg:p-7">
      <div className="flex items-center gap-2.5 mb-3">
        <div className="w-8 h-8 rounded-lg bg-indigo-500/10 ring-1 ring-indigo-500/20 flex items-center justify-center shrink-0">
          <Icon className="w-4 h-4 text-indigo-300" />
        </div>
        <h3 className="font-display text-[16px] font-semibold text-[var(--color-text)]">
          {title}
        </h3>
      </div>
      <div className="text-[13.5px] text-[var(--color-text-muted)] leading-relaxed space-y-2.5">
        {children}
      </div>
    </Card>
  );
}

export default function About() {
  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h2 className="font-display text-2xl lg:text-3xl font-semibold text-[var(--color-text)]">
          About This Project
        </h2>
        <p className="text-[14px] text-[var(--color-text-muted)] mt-2">
          Spam Email Detection Using a Multi-Layer Perceptron Neural Network.
        </p>
      </div>

      <Section icon={Target} title="Problem Statement">
        <p>
          Unwanted spam emails waste users' time, spread phishing links, and
          can carry malware. Simple keyword-blocklist filters are easy to
          bypass and generate many false positives. This project builds a
          content-based spam classifier that learns statistical patterns in
          email text — rather than relying on fixed rules — using an
          Artificial Neural Network.
        </p>
      </Section>

      <Section icon={ListChecks} title="Objectives">
        <ul className="list-disc list-inside space-y-1.5">
          <li>Preprocess raw email text into a clean, normalized form</li>
          <li>Extract numeric features from text using TF-IDF vectorization</li>
          <li>Design and train a Multi-Layer Perceptron neural network for binary classification</li>
          <li>Evaluate the model with standard classification metrics on unseen data</li>
          <li>Compare the neural network against classical ML baselines</li>
          <li>Serve real-time predictions through a REST API and web interface</li>
        </ul>
      </Section>

      <Section icon={Layers} title="Technologies Used">
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5">
          <p><span className="text-[var(--color-text)]">Frontend:</span> React, Vite, Tailwind CSS</p>
          <p><span className="text-[var(--color-text)]">Charts:</span> Recharts</p>
          <p><span className="text-[var(--color-text)]">Backend:</span> Python, Flask, Flask-CORS</p>
          <p><span className="text-[var(--color-text)]">ML/DL:</span> TensorFlow/Keras, Scikit-learn</p>
          <p><span className="text-[var(--color-text)]">Data:</span> Pandas, NumPy</p>
          <p><span className="text-[var(--color-text)]">Persistence:</span> Joblib (vectorizer), Keras (.keras model)</p>
        </div>
      </Section>

      <Section icon={Server} title="System Architecture">
        <p>
          The React frontend (Vite dev server, port 5173) sends the email
          subject and body to a Flask REST API (port 5000) over HTTP. The
          Flask app loads the trained TF-IDF vectorizer and Keras model once
          at startup, transforms incoming text the same way training data
          was transformed, runs a forward pass through the network, and
          returns a JSON response with the predicted label and probability.
          No cloud services or paid APIs are used — inference runs entirely
          locally.
        </p>
      </Section>

      <Section icon={Database} title="Dataset Information">
        <p>
          <span className="text-[var(--color-text)]">Primary dataset:</span>{" "}
          the Enron Spam Dataset — 33,716 real emails with{" "}
          <code className="font-mono text-[12px]">Subject</code>,{" "}
          <code className="font-mono text-[12px]">Message</code>, and{" "}
          <code className="font-mono text-[12px]">Spam/Ham</code> labels,
          roughly balanced (~51% spam).
        </p>
        <p>
          <span className="text-[var(--color-text)]">Limitations:</span> the
          dataset is from the early 2000s corporate email corpus, so spam
          patterns (phrasing, absence of modern phishing techniques like
          QR-code scams) may not perfectly reflect 2026 spam. It is also
          English-only and workplace-email-flavored, so performance on SMS
          text, non-English emails, or heavily obfuscated modern spam may
          differ from the reported test metrics.
        </p>
      </Section>

      <Section icon={Rocket} title="Future Scope">
        <ul className="list-disc list-inside space-y-1.5">
          <li>Use word embeddings (Word2Vec, GloVe) or a Transformer encoder instead of TF-IDF</li>
          <li>Add attention-based explainability instead of raw TF-IDF weight inspection</li>
          <li>Fine-tune on more recent spam samples to track evolving spam tactics</li>
          <li>Add multi-language support</li>
          <li>Package the API behind authentication for multi-user deployment</li>
        </ul>
      </Section>
    </div>
  );
}
