const API_BASE = import.meta.env.VITE_API_URL || "";

export async function sendChat(message, history) {
  const response = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history }),
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* ignore non-JSON errors */
    }
    throw new Error(detail);
  }

  const data = await response.json();
  return data.reply;
}
