import type { ReactNode } from 'react';

export function Loading({ label }: { label: string }) {
  return (
    <p className="state" role="status">
      Loading {label}…
    </p>
  );
}

export function ErrorState({
  title,
  error,
  onRetry,
}: {
  title: string;
  error: Error;
  onRetry: () => void;
}) {
  return (
    <div className="state state-error" role="alert">
      <p>
        <strong>{title}</strong>
      </p>
      <p>{error.message}</p>
      <button type="button" onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="state">{children}</div>;
}
