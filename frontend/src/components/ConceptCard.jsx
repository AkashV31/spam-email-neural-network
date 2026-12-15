import Card from "./Card";

export default function ConceptCard({ term, children }) {
  return (
    <Card className="p-5">
      <h4 className="font-display text-[14px] font-semibold text-[var(--color-text)] mb-1.5">
        {term}
      </h4>
      <p className="text-[13px] text-[var(--color-text-muted)] leading-relaxed">
        {children}
      </p>
    </Card>
  );
}
