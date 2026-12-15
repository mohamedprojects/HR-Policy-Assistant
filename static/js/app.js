// ---------- element references ----------
const messages = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question");
const sendBtn = document.getElementById("send-btn");

const uploadForm = document.getElementById("upload-form");
const adminKeyInput = document.getElementById("admin-key");
const fileInput = document.getElementById("file");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");

// How each source is shown to the user
const SOURCE_LABELS = {
  private_kb: { text: "Company knowledge base", cls: "badge-kb" },
  web_search: { text: "External web search", cls: "badge-web" },
  direct: { text: "Direct reply", cls: "badge-direct" },
  insufficient_evidence: { text: "Not enough evidence", cls: "badge-none" },
};

// ---------- small helpers ----------
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text; // textContent = safe, never runs HTML
  return node;
}

function scrollToBottom() {
  messages.scrollTop = messages.scrollHeight;
}

async function readError(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
  } catch (_) {
    /* response was not JSON */
  }
  return `Request failed (HTTP ${res.status})`;
}

// ---------- chat messages ----------
function addUserMessage(text) {
  const msg = el("div", "msg msg-user");
  msg.appendChild(el("div", "bubble", text));
  messages.appendChild(msg);
  scrollToBottom();
}

function addThinkingMessage() {
  const msg = el("div", "msg msg-bot");
  msg.appendChild(el("div", "bubble thinking", "Thinking… routing, searching and checking the evidence"));
  messages.appendChild(msg);
  scrollToBottom();
  return msg;
}

function renderAnswer(container, data) {
  container.replaceChildren();
  const bubble = el("div", "bubble");

  // 1) Where did the answer come from?
  const label = SOURCE_LABELS[data.source_used] || { text: data.source_used, cls: "badge-none" };
  bubble.appendChild(el("span", `badge ${label.cls}`, label.text));

  // 2) The answer itself
  bubble.appendChild(el("div", "answer", data.answer));

  // 3) Citations
  if (data.citations && data.citations.length) {
    const cites = el("div", "citations");
    cites.appendChild(el("strong", null, "Sources: "));
    data.citations.forEach((c, i) => {
      let item;
      if (c.url && /^https?:\/\//i.test(c.url)) {
        item = el("a", null, c.title || c.url);
        item.href = c.url;
        item.target = "_blank";
        item.rel = "noopener noreferrer";
      } else {
        item = el("span", "cite-file", c.title);
      }
      cites.appendChild(item);
      if (i < data.citations.length - 1) cites.appendChild(document.createTextNode(" · "));
    });
    bubble.appendChild(cites);
  }

  // 4) The agent's decision path, collapsed by default
  if (data.trace && data.trace.length) {
    const details = el("details", "trace");
    details.appendChild(el("summary", null, `How I got this answer (${data.trace.length} steps)`));
    const list = el("ol");
    data.trace.forEach((step) => list.appendChild(el("li", null, step)));
    details.appendChild(list);
    bubble.appendChild(details);
  }

  container.appendChild(bubble);
  scrollToBottom();
}

function renderError(container, message) {
  container.replaceChildren(el("div", "bubble bubble-error", `⚠ ${message}`));
  scrollToBottom();
}

// ---------- sending a question ----------
chatForm.addEventListener("submit", async (event) => {
  event.preventDefault(); // stop the browser from reloading the page

  const question = questionInput.value.trim();
  if (!question) return;

  addUserMessage(question);
  questionInput.value = "";
  sendBtn.disabled = true;
  const pending = addThinkingMessage();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) throw new Error(await readError(res));
    renderAnswer(pending, await res.json());
  } catch (err) {
    renderError(pending, err.message);
  } finally {
    sendBtn.disabled = false;
    questionInput.focus();
  }
});

// Enter sends, Shift+Enter adds a new line
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

// Example question buttons
document.querySelectorAll(".example").forEach((btn) => {
  btn.addEventListener("click", () => {
    questionInput.value = btn.dataset.q;
    chatForm.requestSubmit();
  });
});

// ---------- uploading a document ----------
function setUploadStatus(text, kind) {
  uploadStatus.textContent = text;
  uploadStatus.className = `upload-status ${kind}`;
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const key = adminKeyInput.value.trim();
  const file = fileInput.files[0];
  if (!key || !file) {
    setUploadStatus("Enter the admin key and choose a file.", "error");
    return;
  }

  const form = new FormData();
  form.append("file", file); // field name must match the FastAPI parameter "file"

  uploadBtn.disabled = true;
  setUploadStatus(`Uploading and indexing ${file.name}…`, "info");

  try {
    const res = await fetch("/api/ingest", {
      method: "POST",
      headers: { "X-Admin-Key": key }, // no Content-Type: the browser sets it for FormData
      body: form,
    });
    if (!res.ok) throw new Error(await readError(res));
    const data = await res.json();
    setUploadStatus(`✔ ${data.filename} indexed (${data.chunks} chunks). You can ask about it now.`, "ok");
    fileInput.value = "";
  } catch (err) {
    setUploadStatus(err.message, "error");
  } finally {
    uploadBtn.disabled = false;
  }
});

// ---------- server status ----------
async function checkHealth() {
  const box = document.getElementById("health");
  const text = document.getElementById("health-text");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const allKeys = Object.values(data.configured || {}).every(Boolean);
    box.className = `status ${allKeys ? "ok" : "warn"}`;
    text.textContent = allKeys ? `Online · ${data.llm_model}` : "Online, but some API keys are missing";
  } catch (_) {
    box.className = "status down";
    text.textContent = "Server unreachable";
  }
}

checkHealth();
