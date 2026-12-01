type Message = {
  role: string;
  content: unknown;
  name?: string;
  tool_calls?: unknown;
};

function isMessage(value: unknown): value is Message {
  return (
    typeof value === 'object' &&
    value !== null &&
    'role' in value &&
    typeof value.role === 'string' &&
    'content' in value
  );
}

/** Chat messages hidden in a payload: a list, a batch of lists, or a `messages` key. */
function asMessages(value: unknown): Message[] | null {
  if (Array.isArray(value)) {
    const flat: unknown[] = value.flat();
    return flat.length > 0 && flat.every(isMessage) ? flat : null;
  }
  if (isMessage(value)) return [value];
  if (typeof value === 'object' && value !== null && 'messages' in value) {
    return Object.keys(value).length === 1 ? asMessages(value.messages) : null;
  }
  return null;
}

export function toText(value: unknown): string {
  return typeof value === 'string' ? value : (JSON.stringify(value, null, 2) ?? String(value));
}

function Block({ label, text }: { label: string; text: string }) {
  return (
    <pre className="code" tabIndex={0} role="region" aria-label={label}>
      {text}
    </pre>
  );
}

/**
 * Show any agent payload as plain text. React escapes every string, so markup coming from
 * a model is displayed and never run.
 */
export function ValueView({ label, value }: { label: string; value: unknown }) {
  if (value === null || value === undefined || value === '') {
    return <p className="muted">Nothing recorded.</p>;
  }
  const messages = asMessages(value);
  if (!messages) return <Block label={label} text={toText(value)} />;
  return (
    <ol className="messages" aria-label={label}>
      {messages.map((message, index) => (
        <li key={index}>
          <span className="message-role">
            {message.role}
            {message.name ? ` · ${message.name}` : ''}
          </span>
          {message.content !== '' && (
            <Block label={`${label}, message ${index + 1}`} text={toText(message.content)} />
          )}
          {message.tool_calls !== undefined && (
            <Block label={`${label}, tool calls ${index + 1}`} text={toText(message.tool_calls)} />
          )}
        </li>
      ))}
    </ol>
  );
}
