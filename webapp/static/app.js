/* Frontend-логика: чат, документы, вход администратора. */

/* ===== Минимальный рендер Markdown (без внешних библиотек) ===== */
function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderMarkdown(text) {
  if (!text) return "";
  // Кодовые блоки ```...```
  let parts = String(text).split(/(```[\s\S]*?```)/g);
  return parts.map(function (part) {
    if (/^```/.test(part)) {
      const code = part.replace(/^```(\w*)\n?/, "").replace(/```$/, "");
      return '<pre><code>' + escapeHtml(code) + "</code></pre>";
    }
    return renderInline(part);
  }).join("");
}

function renderInline(part) {
  let html = escapeHtml(part);
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  const lines = html.split("\n");
  let out = [];
  let listOpen = false;
  for (let line of lines) {
    const m = line.match(/^(\s*)[-*]\s+(.*)$/);
    if (m) {
      if (!listOpen) { out.push("<ul>"); listOpen = true; }
      out.push("<li>" + m[2] + "</li>");
    } else {
      if (listOpen) { out.push("</ul>"); listOpen = false; }
      if (line.trim() === "") { out.push(""); }
      else { out.push("<p>" + line + "</p>"); }
    }
  }
  if (listOpen) out.push("</ul>");
  return out.join("");
}

/* ===== Общее состояние ===== */
let adminPassword = null;
let currentFile = null;
let busy = false;
let sourceFilter = "Все источники";
const CATEGORIES = [];

/* ===== Утилиты ===== */
async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let detail = "Ошибка запроса";
    try { const j = await res.json(); detail = j.detail || detail; } catch (e) {}
    throw new Error(detail);
  }
  return res.json();
}

function postJSON(url, body) {
  return api(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

/* ===== Переключение видов ===== */
function switchView(view) {
  if (!view) return;
  const target = document.getElementById("view-" + view);
  if (!target) return;
  document.querySelectorAll(".view").forEach(v => v.classList.add("hidden"));
  target.classList.remove("hidden");
  document.querySelectorAll(".nav-item").forEach(n => {
    n.classList.toggle("active", n.dataset.view === view && !n.dataset.anchor);
  });
  closeMenu();
}
document.querySelectorAll(".nav-item").forEach(n => {
  n.addEventListener("click", () => {
    if (n.dataset.modal) { openModal(n.dataset.modal); return; }
    switchView(n.dataset.view);
  });
});

/* ===== Модальные окна (например, «Возможности») ===== */
function openModal(name) {
  const el = document.getElementById(name + "Modal");
  if (el) el.classList.remove("hidden");
}
function closeModal(name) {
  const el = document.getElementById(name + "Modal");
  if (el) el.classList.add("hidden");
}

/* Кнопка «Возможности» -> окно с описанием возможностей ассистента. */
(function initFeaturesModal() {
  const modal = document.getElementById("featuresModal");
  if (!modal) return;
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.add("hidden"); });
  const closeBtn = document.getElementById("featuresClose");
  if (closeBtn) closeBtn.addEventListener("click", () => modal.classList.add("hidden"));
  const okBtn = document.getElementById("featuresOk");
  if (okBtn) okBtn.addEventListener("click", () => {
    modal.classList.add("hidden");
    const input = document.getElementById("input");
    if (input) input.focus();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") modal.classList.add("hidden"); });
})();

/* ===== Мобильное меню ===== */
/* В новой раскладке бокового меню нет, поэтому функция оставлена как заглушка,
   чтобы switchView продолжал работать без ошибок. */
function closeMenu() { /* боковой панели больше нет */ }

/* ===== Чат ===== */
const messagesEl = document.getElementById("messages");
const inputEl = document.getElementById("input");
const sendBtn = document.getElementById("sendBtn");

function appendMessage(role, contentHtml, opts = {}) {
  const wrap = document.createElement("div");
  wrap.className = "msg " + role;
  wrap.innerHTML =
    '<div class="bubble">' +
      '<div class="content">' + contentHtml + "</div>" +
      (opts.sources && opts.sources.length ? buildSources(opts.sources) : "") +
      (role === "assistant" && !opts.isTyping
        ? '<div class="msg-meta"><button class="copy-btn" data-copy>Копировать</button>' +
          (opts.elapsed ? '<span class="elapsed">' + opts.elapsed + " с</span>" : "") +
          "</div>"
        : "") +
    "</div>";
  messagesEl.appendChild(wrap);
  const box = wrap.querySelector(".content");
  wrap.querySelectorAll("[data-copy]").forEach(btn => {
    btn.addEventListener("click", () => {
      const txt = box.innerText;
      navigator.clipboard.writeText(txt).then(() => {
        btn.textContent = "Скопировано ✓";
        setTimeout(() => (btn.textContent = "Копировать"), 1500);
      });
    });
  });
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrap;
}

function buildSources(sources) {
  const id = "src-" + Math.random().toString(36).slice(2);
  let html =
    '<div class="sources"><button class="sources-toggle" data-src-toggle="' + id + '">' +
    "📚 Источники (" + sources.length + ")</button>" +
    '<div class="sources-body hidden" id="' + id + '">';
  sources.forEach((s) => {
    const tag = s.source_type ? '<span class="source-tag">' + escapeHtml(s.source_type) + "</span>" : "";
    html +=
      '<div class="source-card">' +
        '<div class="source-head"><span class="fname">📄 ' + escapeHtml(s.source) + "</span>" +
        "<span>Стр. " + escapeHtml(String(s.page)) + "</span>" + tag + "</div>" +
        '<div class="source-snippet">' + escapeHtml(s.snippet) + "…</div>" +
      "</div>";
  });
  html += "</div></div>";
  return html;
}

function showTyping() {
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  wrap.id = "typingMsg";
  wrap.innerHTML =
    '<div class="bubble"><div class="typing"><span></span><span></span><span></span></div></div>';
  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function removeTyping() {
  const t = document.getElementById("typingMsg");
  if (t) t.remove();
}

function bindSourceToggles(root) {
  root.querySelectorAll("[data-src-toggle]").forEach(btn => {
    btn.addEventListener("click", () => {
      const body = document.getElementById(btn.dataset.srcToggle);
      body.classList.toggle("hidden");
      btn.textContent = body.classList.contains("hidden")
        ? "📚 Источники (" + (btn.dataset.count || body.children.length) + ")"
        : "📚 Скрыть источники";
    });
  });
}

/* Пример диалога как на макете: ассистент + выбор карты. */
function showGreeting() {
  if (messagesEl.children.length > 0) return;
  appendMessage("user", "<p>Как отменить подписку на сервис?</p>");
  const chips =
    '<div class="card-choice"><span class="cc-logo visa">VISA</span>' +
    '<span class="cc-name">Visa Platinum</span><span class="cc-tail">•• 4532</span></div>' +
    '<div class="card-choice"><span class="cc-logo mir">МИР</span>' +
    '<span class="cc-name">МИР Классик</span><span class="cc-tail">•• 8810</span></div>';
  appendMessage(
    "assistant",
    "<p>Я помогу вам отменить подписку. Пожалуйста, выберите карту, " +
    "с которой списываются средства:</p>" + chips
  );
}

async function sendQuestion() {
  const q = inputEl.value.trim();
  if (!q || busy) return;
  busy = true;
  sendBtn.disabled = true;
  inputEl.value = "";
  autoGrow();

  appendMessage("user", "<p>" + escapeHtml(q) + "</p>");
  showTyping();
  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, filter_source: sourceFilter }),
    });
    if (!res.ok) {
      let detail = "Ошибка запроса";
      try { detail = (await res.json()).detail || detail; } catch (e) {}
      throw new Error(detail);
    }
    await readStream(res);
  } catch (e) {
    removeTyping();
    appendMessage("assistant", "<p>⚠️ " + escapeHtml(e.message) + "</p>");
  } finally {
    busy = false;
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

/* Читает поток SSE: sources -> token -> done/error */
async function readStream(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let text = "";
  let sources = null;
  let elapsed = null;
  let bubble = null;
  let contentEl = null;

  function ensureBubble() {
    if (bubble) return;
    removeTyping();
    bubble = appendMessage("assistant", "", { isTyping: true });
    contentEl = bubble.querySelector(".content");
  }

  function flush() {
    if (contentEl) contentEl.innerHTML = renderMarkdown(text);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop();
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      let evt;
      try { evt = JSON.parse(line.slice(5).trim()); } catch (e) { continue; }
      if (evt.event === "sources") {
        sources = evt.data;
      } else if (evt.event === "token") {
        ensureBubble();
        text += evt.data;
        flush();
      } else if (evt.event === "done") {
        elapsed = evt.data && evt.data.elapsed;
      } else if (evt.event === "error") {
        throw new Error(evt.data);
      }
    }
  }

  removeTyping();
  ensureBubble();
  contentEl.innerHTML = renderMarkdown(text);
  const final = appendMessage("assistant", renderMarkdown(text), {
    sources: sources || [],
    elapsed: elapsed,
  });
  bindSourceToggles(final);
  if (bubble) bubble.remove();
}

sendBtn.addEventListener("click", sendQuestion);
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuestion();
  }
});
function autoGrow() {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + "px";
}
inputEl.addEventListener("input", autoGrow);

/* Кнопка «Начать работу» — фокус на поле ввода. */
const ctaBtn = document.getElementById("ctaBtn");
if (ctaBtn) ctaBtn.addEventListener("click", () => inputEl.focus());

/* ===== Здоровье системы и выбор модели ===== */
const modelSelect = document.getElementById("modelSelect");
const sourceSelect = document.getElementById("sourceSelect");
const statusPill = document.getElementById("statusPill");
const statusText = document.getElementById("statusText");

function setStatus(state, text) {
  const dot = statusPill.querySelector(".dot");
  dot.className = "dot " + (state === "ready" ? "ready" : state === "error" ? "error" : "");
  statusText.textContent = text;
}

function fillModels(list, active) {
  if (!list || !list.length) return;
  const current = Array.from(modelSelect.options).map(o => o.value).join(",");
  if (current !== list.join(",")) {
    modelSelect.innerHTML = "";
    list.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      modelSelect.appendChild(opt);
    });
  }
  if (active) modelSelect.value = active;
}

async function loadHealth() {
  try {
    const h = await api("/api/health");
    fillModels(h.models, h.model);
    if (h.sources && !sourceSelect.options.length) {
      h.sources.forEach(s => {
        const opt = document.createElement("option");
        opt.value = s;
        opt.textContent = s;
        sourceSelect.appendChild(opt);
      });
    }
    let state = "ready";
    let text = "Готов · " + h.model + " · " + h.doc_count + " чанков";
    if (h.path_ok === false) {
      state = "error";
      text = "Путь проекта содержит кириллицу — ChromaDB не откроет базу";
    } else if (!h.ready) {
      state = "";
      text = "Загрузка движка…";
    } else if (h.ollama === false) {
      state = "error";
      text = "Ollama не запущена";
    } else if (h.fallback) {
      text += " (дообученная не установлена)";
    }
    setStatus(state, text);
    return h;
  } catch (e) {
    setStatus("error", "Нет соединения");
    return null;
  }
}

sourceSelect.addEventListener("change", () => {
  sourceFilter = sourceSelect.value;
});

modelSelect.addEventListener("change", async () => {
  try {
    await postJSON("/api/model", { model: modelSelect.value });
    setStatus("ready", "Модель: " + modelSelect.value);
  } catch (e) {
    alert("Не удалось переключить модель: " + e.message);
  }
});

/* ===== Админ: документы ===== */
const adminPass = document.getElementById("adminPass");
const authBtn = document.getElementById("authBtn");
const authError = document.getElementById("authError");
const authCard = document.getElementById("authCard");
const docsPanel = document.getElementById("docsPanel");

authBtn.addEventListener("click", doAuth);
adminPass.addEventListener("keydown", e => { if (e.key === "Enter") doAuth(); });

async function doAuth() {
  authError.textContent = "";
  try {
    await postJSON("/api/auth", { password: adminPass.value });
    adminPassword = adminPass.value;
    authCard.classList.add("hidden");
    docsPanel.classList.remove("hidden");
    await loadDocuments();
  } catch (e) {
    authError.textContent = e.message;
  }
}

function setUploadStatus(msg, cls) {
  const el = document.getElementById("uploadStatus");
  el.textContent = msg;
  el.className = "upload-status " + cls;
}

/* File dropzone */
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dzFile = document.getElementById("dzFile");

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) {
    currentFile = fileInput.files[0];
    dzFile.textContent = currentFile.name;
    setUploadStatus("", "");
  }
});
["dragover", "dragenter"].forEach(ev =>
  dropzone.addEventListener(ev, e => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach(ev =>
  dropzone.addEventListener(ev, e => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", e => {
  if (e.dataTransfer.files.length) {
    currentFile = e.dataTransfer.files[0];
    dzFile.textContent = currentFile.name;
    fileInput.files = e.dataTransfer.files;
    setUploadStatus("", "");
  }
});

/* Категории */
const categorySelect = document.getElementById("categorySelect");
function fillCategories(cats) {
  categorySelect.innerHTML = "";
  cats.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c.key;
    opt.textContent = c.label;
    categorySelect.appendChild(opt);
  });
}

/* Загрузка документа */
const uploadBtn = document.getElementById("uploadBtn");
uploadBtn.addEventListener("click", async () => {
  if (!currentFile || !adminPassword) return;
  uploadBtn.disabled = true;
  setUploadStatus("⏳ Обработка и индексация…", "");
  const fd = new FormData();
  fd.append("password", adminPassword);
  fd.append("category", categorySelect.value);
  fd.append("file", currentFile);
  try {
    const res = await fetch("/api/documents/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ошибка");
    if (data.status === "duplicate") {
      setUploadStatus("⚠️ Документ уже есть в базе", "err");
    } else if (data.status === "ready") {
      setUploadStatus("✅ Добавлено: " + data.chunks + " чанков", "ok");
      currentFile = null;
      dzFile.textContent = "";
      fileInput.value = "";
      await tryRebuildSilent();
      await loadDocuments();
    }
  } catch (e) {
    setUploadStatus("Ошибка: " + e.message, "err");
  } finally {
    uploadBtn.disabled = false;
  }
});

/* Список документов */
async function loadDocuments() {
  try {
    const data = await postJSON("/api/documents", { password: adminPassword });
    const list = document.getElementById("fileList");
    const count = document.getElementById("docCount");
    const files = data.files || {};
    const names = Object.keys(files).sort();
    count.textContent = "Всего файлов: " + names.length + " · чанков: " + data.doc_count;
    list.innerHTML = "";
    if (names.length === 0) {
      list.innerHTML = '<div class="file-row"><span class="fmeta">Документы не найдены.</span></div>';
      return;
    }
    names.forEach(n => {
      const row = document.createElement("div");
      row.className = "file-row";
      row.innerHTML =
        '<span class="fname">📄 ' + escapeHtml(n) + "</span>" +
        '<span class="fmeta">' + escapeHtml(files[n].source_type || "") + " · " + files[n].chunks + " чанков</span>";
      list.appendChild(row);
    });
  } catch (e) {
    const list = document.getElementById("fileList");
    list.innerHTML = '<div class="file-row"><span class="fmeta">' + escapeHtml(e.message) + "</span></div>";
  }
}
document.getElementById("refreshBtn").addEventListener("click", loadDocuments);

/* Пересборка индекса */
const rebuildBtn = document.getElementById("rebuildBtn");
const rebuildStatus = document.getElementById("rebuildStatus");
function setRebuildStatus(msg, cls) {
  rebuildStatus.textContent = msg;
  rebuildStatus.className = "rebuild-status " + cls;
}
rebuildBtn.addEventListener("click", async () => {
  rebuildBtn.disabled = true;
  setRebuildStatus("⏳ Пересборка BM25…", "");
  try {
    await postJSON("/api/documents/rebuild", { password: adminPassword });
    setRebuildStatus("✅ Индекс обновлён", "ok");
  } catch (e) {
    setRebuildStatus("Ошибка: " + e.message, "err");
  } finally {
    rebuildBtn.disabled = false;
  }
});

async function tryRebuildSilent() {
  try {
    await postJSON("/api/documents/rebuild", { password: adminPassword });
  } catch (e) {
    console.warn("Ошибка пересборки индекса:", e);
  }
}

/* ===== Инициализация ===== */
async function healthLoop() {
  const h = await loadHealth();
  // Пока движок грузится — опрашиваем чаще, потом реже.
  setTimeout(healthLoop, h && h.ready ? 30000 : 3000);
}

(function init() {
  fillCategories([
    { key: "01_laws", label: "Законы" },
    { key: "02_cbr_regulations", label: "Положения ЦБ" },
    { key: "03_payment_systems", label: "Платёжные системы" },
    { key: "04_clarifications", label: "Разъяснения ЦБ" },
    { key: "05_articles", label: "Статьи" },
    { key: "06_court_practise", label: "Судебная практика" },
  ]);
  showGreeting();
  healthLoop();
})();
