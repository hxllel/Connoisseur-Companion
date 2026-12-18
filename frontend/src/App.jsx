import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { sendChat } from "./api.js";

const SUGGESTIONS = [
  { label: "Find moody restaurants", prompt: "Find me some moody restaurants" },
  { label: "Tell me about the Gilded Artichoke", prompt: "Tell me about The Gilded Artichoke" },
  { label: "Zen dining in Little Tokyo", prompt: "Find a zen dining experience in Little Tokyo" },
];

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function submit(text) {
    const message = text.trim();
    if (!message || loading) return;

    const history = messages.filter((m) => !m.error);
    setMessages([...messages, { role: "user", content: message }]);
    setInput("");
    setLoading(true);

    try {
      const reply = await sendChat(message, history.map(({ role, content }) => ({ role, content })));
      setMessages((prev) => [...prev, { role: "assistant", content: reply }]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `No pude completar la solicitud: ${error.message}`, error: true },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit(input);
    }
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Connoisseur Companion</h1>
          <p>Your AI guide to California's restaurant scene. Ask for a recommendation by cuisine, ambience, location, or dish.</p>
        </div>
        {messages.length > 0 && (
          <button className="ghost" onClick={() => setMessages([])} disabled={loading}>
            New chat
          </button>
        )}
      </header>

      <main className="chat">
        {messages.length === 0 && (
          <div className="empty">
            <p>Try one of these:</p>
          </div>
        )}

        {messages.map((m, i) => (
          <div key={i} className={`bubble ${m.role} ${m.error ? "error" : ""}`}>
            {m.role === "assistant" ? <ReactMarkdown>{m.content}</ReactMarkdown> : m.content}
          </div>
        ))}

        {loading && (
          <div className="bubble assistant thinking">
            <span className="dot" />
            <span className="dot" />
            <span className="dot" />
          </div>
        )}
        <div ref={bottomRef} />
      </main>

      <div className="suggestions">
        {SUGGESTIONS.map((s) => (
          <button key={s.label} onClick={() => submit(s.prompt)} disabled={loading}>
            {s.label}
          </button>
        ))}
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          submit(input);
        }}
      >
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder='e.g., "Find a romantic restaurant with ocean views"'
          rows={1}
          disabled={loading}
        />
        <button type="submit" className="primary" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  );
}
