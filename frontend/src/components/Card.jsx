export default function Card({ children, className = "", hover = false, ...props }) {
  return (
    <div
      className={`bg-[var(--color-surface)] border border-[var(--color-border)] rounded-2xl
        ${hover ? "transition-colors hover:border-indigo-500/40 hover:bg-[var(--color-surface-hover)]" : ""}
        ${className}`}
      {...props}
    >
      {children}
    </div>
  );
}
