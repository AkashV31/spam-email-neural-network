import { Menu, Circle } from "lucide-react";

export default function TopBar({ title, subtitle, onMenuClick, health }) {
  const isLoading = health === null;
  const isOnline = health?.model_loaded;
  const isReachable = health?.status !== "unreachable";

  let statusColor = "text-[var(--color-text-faint)]";
  let statusLabel = "Checking backend...";
  let dotClass = "bg-[var(--color-text-faint)]";

  if (!isLoading) {
    if (!isReachable) {
      statusColor = "text-[var(--color-spam-soft)]";
      statusLabel = "Backend unreachable";
      dotClass = "bg-[var(--color-spam)]";
    } else if (isOnline) {
      statusColor = "text-[var(--color-ham-soft)]";
      statusLabel = "Model online";
      dotClass = "bg-[var(--color-ham)]";
    } else {
      statusColor = "text-[var(--color-amber)]";
      statusLabel = "Model not trained";
      dotClass = "bg-[var(--color-amber)]";
    }
  }

  return (
    <header className="sticky top-0 z-20 glass px-5 lg:px-8 py-4 flex items-center justify-between">
      <div className="flex items-center gap-3 min-w-0">
        <button
          onClick={onMenuClick}
          className="lg:hidden shrink-0 p-2 -ml-2 rounded-lg text-[var(--color-text-muted)] hover:bg-[var(--color-surface-hover)]"
          aria-label="Open navigation menu"
        >
          <Menu className="w-5 h-5" />
        </button>
        <div className="min-w-0">
          <h1 className="font-display font-semibold text-lg lg:text-xl text-[var(--color-text)] truncate">
            {title}
          </h1>
          {subtitle && (
            <p className="text-[13px] text-[var(--color-text-muted)] truncate hidden sm:block">
              {subtitle}
            </p>
          )}
        </div>
      </div>

      <div
        className={`flex items-center gap-2 px-3 py-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)]/60 text-[12px] font-medium shrink-0 ${statusColor}`}
      >
        <span className="relative flex w-2 h-2">
          <Circle className={`w-2 h-2 rounded-full ${dotClass} fill-current`} strokeWidth={0} />
        </span>
        <span className="hidden sm:inline">{statusLabel}</span>
      </div>
    </header>
  );
}
