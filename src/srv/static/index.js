const messages = document.getElementById("messages");
const agent = document.getElementById("agent");
const model = document.getElementById("model");
const input = document.getElementById("input");
const send = document.getElementById("send");
let conversationId = crypto.randomUUID();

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
  input.focus();
}

async function submit(event) {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || send.disabled) return;
  add(text, "human");
  input.value = "";
  send.disabled = true;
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
  send.disabled = false;
  input.focus();
}

fetch("/api/agents").then(response => response.json()).then(agents => {
  agent.innerHTML = agents.map(id => `<option>${id}</option>`).join("");
});
fetch("/api/models").then(response => response.json()).then(models => {
  model.innerHTML = models.map(id => `<option>${id}</option>`).join("");
});
document.getElementById("form").addEventListener("submit", submit);
document.getElementById("new").addEventListener("click", reset);
agent.addEventListener("change", reset);
model.addEventListener("change", reset);
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) submit(event);
});
