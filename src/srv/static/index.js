const messages = document.getElementById("messages");
const agent = document.getElementById("agent");
const model = document.getElementById("model");
const input = document.getElementById("input");
const send = document.getElementById("send");
const spans = document.getElementById("spans");
const live = document.getElementById("live");
const expanded = new Set();
let conversationId = crypto.randomUUID();
let trace = [];
let traceText = "";
let polling = null;
let requested = 0;
let shown = 0;

function add(text, kind) {
  messages.querySelector(".empty")?.remove();
  const element = document.createElement("div");
  element.className = `message ${kind}`;
  element.textContent = text;
  messages.append(element);
  messages.scrollTop = messages.scrollHeight;
}

function reset() {
  conversationId = crypto.randomUUID();
  messages.innerHTML = '<p class="empty">Pick a model and say something.</p>';
  trace = [];
  traceText = "";
  expanded.clear();
  renderTrace();
  input.focus();
}

function node(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function duration(span) {
  if (span.duration_ms === null) return "…";
  if (span.duration_ms < 1000) return `${span.duration_ms.toFixed(span.duration_ms < 10 ? 1 : 0)} ms`;
  return `${(span.duration_ms / 1000).toFixed(2)} s`;
}

function summary(data) {
  return Object.entries(data).map(([key, value]) => {
    if (value === null || value === "" || (Array.isArray(value) && !value.length)) return null;
    if (typeof value !== "object") return `${key} ${value}`;
    if (Array.isArray(value)) return value.every(item => typeof item !== "object") ? `${key} ${value.join(", ")}` : `${key} [${value.length}]`;
    if (typeof value.content === "string") return `${key} "${value.content}"`;
    if (typeof value.name === "string") return `${key} ${value.name}`;
    return null;
  }).filter(Boolean).join(" · ");
}

function renderSpan(span, depth) {
  const stopped = span.status === "running" && polling === null;
  const element = node("div", "span");
  element.style.setProperty("--depth", depth);
  const row = node("div", "row");
  row.title = [span.start_message, span.end_message].filter(Boolean).join(" → ");
  row.append(node("span", `dot ${stopped ? "error" : span.status}`), node("span", `kind ${span.trace_type}`, span.trace_type), node("span", "name", span.start_message), node("span", "summary", span.end_message ?? summary(span.input)), node("span", "time", stopped ? "stopped" : duration(span)));
  row.addEventListener("click", () => {
    expanded.has(span.id) ? expanded.delete(span.id) : expanded.add(span.id);
    renderTrace();
  });
  element.append(row);
  if (span.error) element.append(node("div", "span-error", span.error));
  if (expanded.has(span.id)) element.append(node("pre", "detail", JSON.stringify({ input: span.input, output: span.output }, null, 2)));
  return element;
}

function renderTrace() {
  const ids = new Set(trace.map(span => span.id));
  const children = new Map();
  for (const span of trace) {
    const parent = ids.has(span.parent_id) ? span.parent_id : null;
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(span);
  }
  const elements = [];
  const walk = (parent, depth) => {
    for (const span of children.get(parent) ?? []) {
      elements.push(renderSpan(span, depth));
      walk(span.id, depth + 1);
    }
  };
  walk(null, 0);
  const atBottom = spans.scrollHeight - spans.scrollTop - spans.clientHeight < 40;
  spans.replaceChildren(...(elements.length ? elements : [node("p", "empty", "The steps of the agent appear here while it works.")]));
  if (atBottom) spans.scrollTop = spans.scrollHeight;
}

async function loadTrace() {
  const id = conversationId;
  const number = ++requested;
  const response = await fetch(`/api/traces/${id}`).catch(() => null);
  if (!response?.ok || id !== conversationId || number < shown) return;
  shown = number;
  const text = await response.text();
  if (text === traceText) return;
  traceText = text;
  trace = JSON.parse(text);
  renderTrace();
}

function watch(running) {
  clearInterval(polling);
  polling = running ? setInterval(loadTrace, 400) : null;
  live.textContent = running ? "live" : "idle";
  live.classList.toggle("on", running);
  renderTrace();
  loadTrace();
}

async function submit(event) {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || send.disabled) return;
  add(text, "human");
  input.value = "";
  send.disabled = true;
  watch(true);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: conversationId, agent: agent.value, model: model.value, message: text })
    });
    const data = await response.json();
    response.ok ? add(data.reply, "ai") : add(data.detail, "error");
  } catch (error) {
    add(String(error), "error");
  }
  watch(false);
  send.disabled = false;
  input.focus();
}

fetch("/api/agents").then(response => response.json()).then(agents => {
  agent.innerHTML = agents.map(id => `<option>${id}</option>`).join("");
});
fetch("/api/models").then(response => response.json()).then(models => {
  model.innerHTML = models.map(id => `<option>${id}</option>`).join("");
});
renderTrace();
document.getElementById("form").addEventListener("submit", submit);
document.getElementById("new").addEventListener("click", reset);
document.getElementById("toggle").addEventListener("click", () => document.body.classList.toggle("trace-hidden"));
agent.addEventListener("change", reset);
model.addEventListener("change", reset);
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) submit(event);
});
