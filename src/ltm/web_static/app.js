const $ = (selector) => document.querySelector(selector);
const memoryList = $("#memory-list");
const addMessage = $("#add-message");
const askMessage = $("#ask-message");

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (options.method && options.method !== "GET") {
    headers["Content-Type"] = "application/json";
    headers["X-LTM-Request"] = "1";
  }
  const response = await fetch(path, { ...options, headers, cache: "no-store" });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || ("Request failed (" + response.status + ")"));
  return data;
}

function escapeText(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[char]);
}

function renderMemories(items) {
  $("#memory-count").textContent = String(items.length);
  if (!items.length) {
    memoryList.innerHTML = '<div class="empty-state">No memories yet. Add a note to start building your local knowledge base.</div>';
    return;
  }
  memoryList.innerHTML = items.map((item) =>
    '<article class="memory-item"><div class="memory-copy"><p>' +
    escapeText(item.content) +
    '</p><div class="memory-meta"><span class="category">' +
    escapeText(item.category || "fact") +
    '</span><span>Updated ' +
    escapeText((item.updated_at || "").slice(0, 10) || "recently") +
    '</span></div></div><button class="delete-button" data-delete="' +
    escapeText(item.id) + '" aria-label="Delete memory: ' + escapeText(item.content.slice(0, 80)) + '">Delete</button></article>'
  ).join("");
}

let viewRequest = 0;

async function loadMemories() {
  const requestId = ++viewRequest;
  memoryList.innerHTML = '<div class="empty-state">Loading memories…</div>';
  try {
    const data = await api("/api/memories");
    if (requestId !== viewRequest) return;
    renderMemories(data.memories || []);
  } catch (error) {
    if (requestId !== viewRequest) return;
    memoryList.innerHTML = '<div class="empty-state">' + escapeText(error.message) + '</div>';
  }
}

function showView(name) {
  // Invalidate pending list/search responses when navigation changes views.
  ++viewRequest;
  clearTimeout(searchTimer);
  document.querySelectorAll(".view").forEach((view) => view.classList.toggle("active", view.id === "view-" + name));
  document.querySelectorAll(".nav-item").forEach((button) => {
    const isCurrent = button.dataset.view === name;
    button.classList.toggle("active", isCurrent);
    if (isCurrent) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $("#crumb-current").textContent = name === "ask" ? "Ask memory" : "Memories";
}

document.querySelectorAll(".nav-item").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

$("#refresh-button").addEventListener("click", loadMemories);

let searchTimer;
$("#search-input").addEventListener("input", (event) => {
  clearTimeout(searchTimer);
  const requestId = ++viewRequest;
  const query = event.target.value.trim();
  searchTimer = setTimeout(async () => {
    if (!query) return loadMemories();
    if (query.length > 4000) return;
    try {
      const data = await api("/api/search?q=" + encodeURIComponent(query));
      if (requestId !== viewRequest) return;
      renderMemories(data.results || []);
    } catch (error) {
      if (requestId !== viewRequest) return;
      memoryList.innerHTML = '<div class="empty-state">' + escapeText(error.message) + '</div>';
    }
  }, 180);
});

$("#add-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = $("#add-form");
  const button = event.submitter || form.querySelector('button[type="submit"]');
  button.disabled = true;
  addMessage.textContent = "Saving…";
  try {
    await api("/api/memories", {
      method: "POST",
      body: JSON.stringify({
        content: $("#memory-content").value,
        category: $("#memory-category").value
      })
    });
    $("#memory-content").value = "";
    addMessage.textContent = "Memory saved locally.";
    await loadMemories();
  } catch (error) {
    addMessage.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

memoryList.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-delete]");
  if (!button) return;
  if (!window.confirm("Delete this memory version from the live database? Its original conversation turn is retained. Backups and exports are not affected.")) return;
  button.disabled = true;
  try {
    await api("/api/memories/" + button.dataset.delete, { method: "DELETE" });
    await loadMemories();
  } catch (error) {
    window.alert(error.message);
    button.disabled = false;
  }
});

$("#ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!$("#provider-consent").checked) {
    askMessage.textContent = "Please confirm external provider processing before sending.";
    return;
  }
  // Consent is deliberately one-shot: every external request needs a fresh confirmation.
  $("#provider-consent").checked = false;
  const button = $("#ask-button");
  button.disabled = true;
  askMessage.textContent = "Waiting for the configured provider…";
  $("#answer-box").hidden = true;
  try {
    const data = await api("/api/ask", {
      method: "POST",
      body: JSON.stringify({
        question: $("#question-input").value,
        allow_external_provider: true
      })
    });
    $("#answer-text").textContent = data.answer || "";
    $("#answer-box").hidden = false;
    askMessage.textContent = "Response received. Review it against your source memories.";
  } catch (error) {
    askMessage.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

api("/api/status").then((status) => {
  if (!status.provider_enabled) {
    askMessage.textContent = "AI provider is disabled by server configuration. Memory browsing and manual notes work without it.";
  }
}).catch(() => {});

loadMemories();
