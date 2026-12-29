import { COLORS } from './theme';

export default function Brand() {
  return (
    <div className="brand">
      <svg className="brand-mark" viewBox="0 0 32 32" width="26" height="26" aria-hidden>
        <rect x="3" y="4" width="26" height="7" rx="3" fill={COLORS.events} />
        <rect x="3" y="13" width="18" height="6" rx="3" fill={COLORS.model} transform="translate(4)" />
        <rect x="3" y="22" width="26" height="5" rx="2.5" fill={COLORS.training} />
      </svg>
      <div className="brand-text">
        <span className="brand-name">Gradflow</span>
        <span className="brand-tag">visual machine learning</span>
      </div>
    </div>
  );
}
