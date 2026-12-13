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
  return element;
}

function escape(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function inline(text) {
  const codes = [];
  return escape(text)
    .replace(/`([^`]+)`/g, (_, code) => `\u0000${codes.push(code) - 1}\u0000`)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*(?!\s)([^*]+?)\*(?!\w)/g, "$1<em>$2</em>")
    .replace(/~~(.+?)~~/g, "<del>$1</del>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\u0000(\d+)\u0000/g, (_, index) => `<code>${codes[index]}</code>`);
}

const blocks = {
  fence: /^\s*```/,
  heading: /^(#{1,6})\s+(.*)$/,
  rule: /^\s*([-*_])(\s*\1){2,}\s*$/,
  quote: /^\s*>/,
  item: /^\s*([-*+]|\d+[.)])\s+(.*)$/,
  divider: /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/
};

function cells(line) {
  return line.trim().replace(/^\||\|$/g, "").split("|").map(cell => inline(cell.trim()));
}

function markdown(source) {
  const lines = source.replace(/\r/g, "").split("\n");
  const html = [];
  let index = 0;
  const starts = line => [blocks.fence, blocks.heading, blocks.rule, blocks.quote, blocks.item].some(pattern => pattern.test(line));
  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index++;
    } else if (blocks.fence.test(line)) {
      const code = [];
      while (++index < lines.length && !blocks.fence.test(lines[index])) code.push(lines[index]);
      index++;
      html.push(`<pre><code>${escape(code.join("\n"))}</code></pre>`);
    } else if (blocks.heading.test(line)) {
      const [, hashes, text] = line.match(blocks.heading);
      html.push(`<h${hashes.length}>${inline(text)}</h${hashes.length}>`);
      index++;
    } else if (blocks.rule.test(line)) {
      html.push("<hr>");
      index++;
    } else if (blocks.quote.test(line)) {
      const quote = [];
      while (index < lines.length && blocks.quote.test(lines[index])) quote.push(lines[index++].replace(/^\s*>\s?/, ""));
      html.push(`<blockquote>${markdown(quote.join("\n"))}</blockquote>`);
    } else if (blocks.item.test(line)) {
      const ordered = /\d/.test(line.match(blocks.item)[1]);
      const first = parseInt(line.match(blocks.item)[1], 10);
      const items = [];
      while (index < lines.length) {
        const match = lines[index].match(blocks.item);
        const next = lines.slice(index).find(other => other.trim());
        if (match && /\d/.test(match[1]) === ordered) items.push(match[2]);
        else if (!lines[index].trim() && next?.match(blocks.item) && /\d/.test(next.match(blocks.item)[1]) === ordered) items.push(null);
        else if (lines[index].trim() && /^\s{2,}/.test(lines[index]) && items.length) items[items.length - 1] += " " + lines[index].trim();
        else break;
        index++;
      }
      const tag = ordered ? "ol" : "ul";
      const start = ordered && first !== 1 ? ` start="${first}"` : "";
      html.push(`<${tag}${start}>${items.filter(item => item !== null).map(item => `<li>${inline(item)}</li>`).join("")}</${tag}>`);
    } else if (line.includes("|") && blocks.divider.test(lines[index + 1] ?? "")) {
      const head = cells(line);
      const rows = [];
      index += 2;
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) rows.push(cells(lines[index++]));
      html.push(`<table><thead><tr>${head.map(cell => `<th>${cell}</th>`).join("")}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
    } else {
      const paragraph = [];
      while (index < lines.length && lines[index].trim() && !starts(lines[index]) && !(paragraph.length && blocks.divider.test(lines[index]))) paragraph.push(lines[index++]);
      html.push(`<p>${paragraph.map(inline).join("<br>")}</p>`);
    }
  }
  return html.join("");
}

function show(bubble, text) {
  const atBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 40;
  bubble.classList.remove("pending");
  bubble.innerHTML = markdown(text);
  if (atBottom) messages.scrollTop = messages.scrollHeight;
}

function fail(bubble, text) {
  if (bubble.classList.contains("pending")) bubble.remove();
  add(text, "error");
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

function source(span) {
  const owner = span.method.split(".").slice(0, -1).join(".");
  return span.class_name && span.class_name !== owner ? `${span.class_name} · ${span.method}` : span.method;
}

function renderSpan(span, depth) {
  const stopped = span.status === "running" && polling === null;
  const element = node("div", "span");
  element.style.setProperty("--depth", depth);
  const row = node("div", "row");
  row.title = [...span.callers, span.method].join(" → ");
  row.append(node("span", `dot ${stopped ? "error" : span.status}`), node("span", `kind ${span.trace_type}`, span.trace_type), node("span", "name", source(span)), node("span", "caller", span.callers.length ? `← ${span.callers.at(-1)}` : ""), node("span", "time", stopped ? "stopped" : duration(span)));
  row.addEventListener("click", () => {
    expanded.has(span.id) ? expanded.delete(span.id) : expanded.add(span.id);
    renderTrace();
  });
  element.append(row, node("div", "span-message", span.end_message ? `${span.start_message} → ${span.end_message}` : span.start_message));
  if (span.error) element.append(node("div", "span-error", span.error));
  if (expanded.has(span.id)) element.append(node("pre", "detail", JSON.stringify({ class: span.class_name, method: span.method, callers: span.callers, input: span.input, output: span.output }, null, 2)));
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
  const bubble = add("", "ai pending");
  input.value = "";
  send.disabled = true;
  watch(true);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: conversationId, agent: agent.value, model: model.value, message: text })
    });
    if (!response.ok) throw new Error((await response.json()).detail);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let reply = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const event of lines.filter(Boolean).map(line => JSON.parse(line))) {
        if (event.type === "error") fail(bubble, event.text);
        else show(bubble, reply = event.type === "text" ? reply + event.text : event.text);
      }
    }
  } catch (error) {
    fail(bubble, error.message);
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
