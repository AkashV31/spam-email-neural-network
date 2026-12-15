import { NavLink } from "react-router-dom";
import {
  LayoutDashboard,
  ScanSearch,
  Network,
  BarChart3,
  Info,
  ShieldCheck,
  Cpu,
} from "lucide-react";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/analyze", label: "Analyze an Email", icon: ScanSearch },
  { to: "/architecture", label: "Model Architecture", icon: Network },
  { to: "/evaluation", label: "Model Evaluation", icon: BarChart3 },
  { to: "/about", label: "About Project", icon: Info },
];

export default function Sidebar({ open, onClose }) {
  return (
    <>
      {/* Mobile backdrop */}
      {open && (
        <div
          className="fixed inset-0 bg-black/60 z-30 lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed lg:sticky top-0 left-0 h-screen w-72 shrink-0 z-40
          bg-[var(--color-bg-elevated)] border-r border-[var(--color-border)]
          flex flex-col transition-transform duration-200
          ${open ? "translate-x-0" : "-translate-x-full lg:translate-x-0"}`}
      >
        {/* Logo */}
        <div className="flex items-center gap-3 px-6 py-6 border-b border-[var(--color-border)]">
          <div className="relative flex items-center justify-center w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-400 shrink-0">
            <ShieldCheck className="w-5 h-5 text-[#0a0f1e]" strokeWidth={2.5} />
          </div>
          <div className="min-w-0">
            <p className="font-display font-semibold text-[15px] text-[var(--color-text)] leading-tight">
              SpamGuard NN
            </p>
            <p className="text-[11px] text-[var(--color-text-faint)] leading-tight truncate">
              Neural Network Email Security
            </p>
          </div>
        </div>

        {/* Nav */}
        <nav className="flex-1 overflow-y-auto px-4 py-5 space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={onClose}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-[14px] font-medium transition-colors
                ${
                  isActive
                    ? "bg-indigo-500/12 text-[var(--color-indigo-soft)] border border-indigo-500/25"
                    : "text-[var(--color-text-muted)] border border-transparent hover:bg-[var(--color-surface-hover)] hover:text-[var(--color-text)]"
                }`
              }
            >
              <Icon className="w-[18px] h-[18px] shrink-0" strokeWidth={2} />
              {label}
            </NavLink>
          ))}
        </nav>

        {/* Footer */}
        <div className="px-6 py-5 border-t border-[var(--color-border)]">
          <p className="text-[11px] text-[var(--color-text-faint)] leading-relaxed">
            TF-IDF + MLP Neural Network
            <br />
            TensorFlow / Keras · Flask API
          </p>
          <div className="flex items-center gap-2 mt-3 text-[11px] text-[var(--color-text-faint)]">
            <Cpu className="w-3.5 h-3.5" />
            <span>Local inference — no cloud API</span>
          </div>
        </div>
      </aside>
    </>
  );
}
