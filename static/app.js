// Local backend: keep http://localhost:8000. Same-origin hosting: use "".
// Render: replace with your deployed backend URL, for example "https://your-api.onrender.com".
const API_BASE_URL = "";
const USE_MOCK_API = false;

const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const sendButton = document.querySelector("#send-button");
const sendLabel = document.querySelector("#send-label");
const clearButton = document.querySelector("#clear-button");
const errorMessage = document.querySelector("#error-message");
const authOverlay = document.querySelector("#auth-overlay");
const authForm = document.querySelector("#auth-form");
const authTitle = document.querySelector("#auth-title");
const authEmail = document.querySelector("#auth-email");
const authPassword = document.querySelector("#auth-password");
const authSubmit = document.querySelector("#auth-submit");
const authToggle = document.querySelector("#auth-toggle");
const authError = document.querySelector("#auth-error");
const account = document.querySelector("#account");
const userEmail = document.querySelector("#user-email");
const logoutButton = document.querySelector("#logout-button");
const historyList = document.querySelector("#history-list");
const tokenUsage = document.querySelector("#token-usage");

let busy = false;
let requestController = null;
let currentConversationId = null;
const conversationHistory = [];

function setError(message = "") {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function updateWelcome() {
  welcome.hidden = messages.childElementCount > 0;
}

let lastReplyTokens = null;

function addTokenBadge(row, tokens) {
  const badge = document.createElement("span");
  badge.className = "token-badge";
  badge.textContent = `${tokens.toLocaleString()} tokens`;
  row.append(badge);
}

function addMessage(text, role, options = {}) {
  const row = document.createElement("div");
  row.className = `message-row ${role}${options.thinking ? " thinking" : ""}`;
  if (role !== "user") {
    const avatar = document.createElement("span");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "m";
    row.append(avatar);
  }
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.dir = "auto";
  if (options.thinking) {
    bubble.setAttribute("aria-label", "Thinking");
    bubble.innerHTML = "<span></span><span></span><span></span>";
  } else if (role === "assistant") {
    bubble.innerHTML = renderReply(text);
  } else {
    bubble.textContent = text;
  }
  row.append(bubble);
  if (role !== "user" && !options.thinking && typeof options.tokens === "number") {
    addTokenBadge(row, options.tokens);
  }
  messages.append(row);
  updateWelcome();
  row.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return { row, bubble };
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// Turns a reply into HTML. Everything is escaped first, so the model's text
// can't inject markup; only **bold**, *italic*, paragraphs, and line breaks are added.
function renderReply(text) {
  return escapeHtml(text)
    .split(/\n\s*\n/)
    .map(paragraph => {
      const formatted = paragraph
        .replace(/\*\*(.+?)\*\*/gs, "<strong>$1</strong>")
        .replace(/(^|[^*])\*(?!\s)(.+?)\*/g, "$1<em>$2</em>");
      return `<p>${formatted.replace(/\n/g, "<br>")}</p>`;
    })
    .join("");
}

function setBusy(value) {
  busy = value;
  sendButton.disabled = value;
  sendLabel.textContent = value ? "Thinking" : "Send";
  sendButton.setAttribute("aria-label", value ? "Waiting for response" : "Send message");
}

function mockReply(message) {
  const normalized = message.toLowerCase();
  if (normalized.includes("conditioning")) {
    return "Classical conditioning is learning by association: a previously neutral cue comes to trigger a response (like a sound predicting food). Operant conditioning is learning through consequences: a behavior becomes more or less likely depending on rewards or costs. In short, classical conditioning links cues; operant conditioning links actions to outcomes.";
  }
  if (normalized.includes("memory")) {
    return "A useful simple model describes three steps: encoding (taking information in), storage (keeping it over time), and retrieval (bringing it back when needed). Attention and meaning help with encoding, while practice and sleep can support retention. Memory is reconstructive, so recalling something can also reshape it.";
  }
  if (normalized.includes("dissonance")) {
    return "Cognitive dissonance is the uncomfortable tension that can happen when our actions conflict with our beliefs. For example, someone who values health but smokes might reduce that tension by quitting, changing their view of smoking, or explaining the behavior away. The idea was developed by psychologist Leon Festinger.";
  }
  return `Good question. “${message}” touches on ideas psychologists study by looking at patterns in thinking, feeling, and behavior. A helpful way to explore it is to define the key concept, look at a concrete example, and then consider what evidence supports the explanation. When your backend is connected, it can provide a tailored answer here.`;
}

async function getReply(message, signal) {
  lastReplyTokens = null;
  if (USE_MOCK_API) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(resolve, 750);
      signal.addEventListener("abort", () => {
        clearTimeout(timer);
        reject(new DOMException("Request cancelled", "AbortError"));
      }, { once: true });
    });
    return mockReply(message);
  }

  const response = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, conversation_id: currentConversationId }),
    credentials: "include",
    signal,
  });
  if (response.status === 401) {
    showAuth("Your session has ended. Please log in again.");
    throw new Error("Please log in to continue.");
  }
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("The server returned an unreadable response.");
  }
  if (!response.ok) {
    const resetNote = data.resets_at ? ` It resets at ${formatResetTime(data.resets_at)}.` : "";
    throw new Error((data.error || `Request failed (${response.status}).`) + resetNote);
  }
  if (typeof data.reply !== "string") throw new Error("The server response is missing a reply.");
  currentConversationId = data.conversation_id ?? currentConversationId;
  lastReplyTokens = typeof data.tokens === "number" ? data.tokens : null;
  return data.reply;
}

async function sendMessage(value) {
  const message = value.trim();
  if (!message || busy) return;
  setError();
  addMessage(message, "user");
  input.value = "";
  resizeInput();
  const pending = addMessage("", "assistant", { thinking: true });
  requestController = new AbortController();
  setBusy(true);
  try {
    const reply = await getReply(message, requestController.signal);
    pending.bubble.innerHTML = renderReply(reply);
    if (lastReplyTokens !== null) addTokenBadge(pending.row, lastReplyTokens);
    pending.row.classList.remove("thinking");
    pending.bubble.removeAttribute("aria-label");
    conversationHistory.push(
      { role: "user", content: message },
      { role: "assistant", content: reply },
    );
    loadConversationList();
    refreshUsage();
  } catch (error) {
    pending.row.remove();
    if (error.name !== "AbortError") {
      setError(error.message || "Could not reach the tutor. Check your connection and try again.");
    }
  } finally {
    requestController = null;
    setBusy(false);
  }
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
}

form.addEventListener("submit", event => {
  event.preventDefault();
  if (busy) {
    requestController?.abort();
    return;
  }
  sendMessage(input.value);
});

input.addEventListener("input", resizeInput);
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (busy) requestController?.abort();
    else form.requestSubmit();
  }
});

document.querySelectorAll(".suggestion").forEach(button => {
  button.addEventListener("click", () => {
    input.value = button.dataset.prompt;
    resizeInput();
    input.focus();
    form.requestSubmit();
  });
});

function updateTokenUsage(used, limit, resetsAt) {
  const resetText = resetsAt ? ` · resets ${formatResetTime(resetsAt)}` : "";
  tokenUsage.textContent = `${used.toLocaleString()} / ${limit.toLocaleString()} today${resetText}`;
}

function formatResetTime(iso) {
  return new Date(iso).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", hour12: true });
}

async function refreshUsage() {
  try {
    const response = await fetch(`${API_BASE_URL}/me`, { credentials: "include" });
    if (!response.ok) return;
    const data = await response.json();
    updateTokenUsage(data.tokens_used, data.token_limit, data.resets_at);
  } catch {
    // Keep the last known number if the server can't be reached.
  }
}

function renderConversation(conversationId, turns) {
  resetConversation();
  currentConversationId = conversationId;
  for (const turn of turns) {
    addMessage(turn.content, turn.role, { tokens: turn.tokens });
    conversationHistory.push(turn);
  }
  updateWelcome();
  highlightActive();
}

function highlightActive() {
  historyList.querySelectorAll(".history-item").forEach(button => {
    button.classList.toggle("active", Number(button.dataset.id) === currentConversationId);
  });
}

async function loadConversation(id) {
  try {
    const response = await fetch(`${API_BASE_URL}/api/conversations/${id}`, { credentials: "include" });
    if (!response.ok) {
      setError("Could not open that conversation.");
      return;
    }
    const data = await response.json();
    renderConversation(data.conversation_id, data.messages);
    closeDrawer();
  } catch {
    setError("Could not open that conversation.");
  }
}

async function deleteConversation(id) {
  if (!confirm("Delete this conversation? This can't be undone.")) return;
  try {
    const response = await fetch(`${API_BASE_URL}/api/conversations/${id}`, {
      method: "DELETE",
      credentials: "include",
    });
    if (!response.ok) {
      setError("Could not delete that conversation.");
      return;
    }
  } catch {
    setError("Could not delete that conversation.");
    return;
  }
  if (currentConversationId === id) resetConversation();
  loadConversationList();
}

async function loadConversationList() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/conversations`, { credentials: "include" });
    if (!response.ok) return;
    const data = await response.json();
    historyList.replaceChildren();
    if (data.conversations.length === 0) {
      const empty = document.createElement("p");
      empty.className = "history-empty";
      empty.textContent = "No conversations yet.";
      historyList.append(empty);
    }
    for (const item of data.conversations) {
      const row = document.createElement("div");
      row.className = "history-row";
      const button = document.createElement("button");
      button.type = "button";
      button.className = "history-item";
      button.dataset.id = item.id;
      button.textContent = item.title;
      button.addEventListener("click", () => loadConversation(item.id));
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "history-delete";
      remove.setAttribute("aria-label", "Delete conversation");
      remove.title = "Delete conversation";
      remove.textContent = "×";
      remove.addEventListener("click", () => deleteConversation(item.id));
      row.append(button, remove);
      historyList.append(row);
    }
    highlightActive();
  } catch {
    // Leave the list as it is if it can't be refreshed.
  }
}

async function loadHistory() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/conversation/current`, { credentials: "include" });
    if (!response.ok) return;
    const data = await response.json();
    renderConversation(data.conversation_id, data.messages);
    loadConversationList();
  } catch {
    // If the history can't load, the user simply starts with an empty chat.
  }
}

let authMode = "login";

function setAuthMode(mode) {
  authMode = mode;
  const isLogin = mode === "login";
  authTitle.textContent = isLogin ? "Log in to Mindspace" : "Create your account";
  authSubmit.textContent = isLogin ? "Log in" : "Sign up";
  authPassword.autocomplete = isLogin ? "current-password" : "new-password";
  authToggle.textContent = isLogin ? "Need an account? Sign up" : "Already have an account? Log in";
  authError.hidden = true;
}

function showApp(email) {
  authOverlay.hidden = true;
  account.hidden = false;
  userEmail.textContent = email;
  input.focus();
}

function showAuth(message = "") {
  authOverlay.hidden = false;
  historyList.replaceChildren();
  account.hidden = true;
  authError.textContent = message;
  authError.hidden = !message;
  authEmail.focus();
}

function resetConversation() {
  requestController?.abort();
  currentConversationId = null;
  messages.replaceChildren();
  conversationHistory.length = 0;
  setError();
  updateWelcome();
  input.value = "";
  resizeInput();
}

async function checkSession() {
  try {
    const response = await fetch(`${API_BASE_URL}/me`, { credentials: "include" });
    if (response.ok) {
      const data = await response.json();
      showApp(data.email);
      updateTokenUsage(data.tokens_used, data.token_limit, data.resets_at);
      loadHistory();
    } else {
      showAuth();
    }
  } catch {
    showAuth("Could not reach the server. Try again in a moment.");
  }
}

authToggle.addEventListener("click", () => {
  setAuthMode(authMode === "login" ? "signup" : "login");
});

authForm.addEventListener("submit", async event => {
  event.preventDefault();
  authSubmit.disabled = true;
  authError.hidden = true;
  try {
    const endpoint = authMode === "login" ? "/login" : "/register";
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify({ email: authEmail.value, password: authPassword.value }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || (authMode === "login"
        ? "Could not log in. Please try again."
        : "Could not create the account. Passwords need at least 8 characters."));
    }
    authPassword.value = "";
    showApp(data.email);
    loadHistory();
    refreshUsage();
  } catch (error) {
    authError.textContent = error.message;
    authError.hidden = false;
  } finally {
    authSubmit.disabled = false;
  }
});

logoutButton.addEventListener("click", async () => {
  try {
    await fetch(`${API_BASE_URL}/logout`, { method: "POST", credentials: "include" });
  } finally {
    resetConversation();
    setAuthMode("login");
    showAuth();
  }
});

// ---------- Sidebar: collapses on desktop, slides out as a drawer on phones ----------

const appShell = document.querySelector(".app-shell");
const sidebarToggle = document.querySelector("#sidebar-toggle");
const sidebarBackdrop = document.querySelector("#sidebar-backdrop");
const phoneQuery = window.matchMedia("(max-width: 760px)");

function isPhone() {
  return phoneQuery.matches;
}

function sidebarIsOpen() {
  return isPhone()
    ? appShell.classList.contains("drawer-open")
    : !appShell.classList.contains("sidebar-collapsed");
}

function setSidebarOpen(open) {
  if (isPhone()) {
    appShell.classList.toggle("drawer-open", open);
  } else {
    appShell.classList.toggle("sidebar-collapsed", !open);
    try {
      localStorage.setItem("sidebarOpen", String(open));
    } catch {
      // Storage may be blocked; the sidebar just won't remember its state.
    }
  }
  sidebarToggle.setAttribute("aria-expanded", String(open));
}

function closeDrawer() {
  if (isPhone()) setSidebarOpen(false);
}

function restoreSidebar() {
  // Called on load and when the screen crosses the phone breakpoint.
  appShell.classList.remove("drawer-open");
  let open = true;
  try {
    open = localStorage.getItem("sidebarOpen") !== "false";
  } catch {
    // Use the default if storage can't be read.
  }
  appShell.classList.toggle("sidebar-collapsed", !open);
  sidebarToggle.setAttribute("aria-expanded", String(isPhone() ? false : open));
}

sidebarToggle.addEventListener("click", () => setSidebarOpen(!sidebarIsOpen()));
sidebarBackdrop.addEventListener("click", closeDrawer);
phoneQuery.addEventListener("change", restoreSidebar);
restoreSidebar();

checkSession();

clearButton.addEventListener("click", () => {
  requestController?.abort();
  currentConversationId = null;
  highlightActive();
  messages.replaceChildren();
  conversationHistory.length = 0;
  setError();
  updateWelcome();
  input.value = "";
  resizeInput();
  input.focus();
});
