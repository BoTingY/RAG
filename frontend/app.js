const state = {
  statusTimer: null,
};

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `请求失败：${response.status}`);
  }
  return data;
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function relationName(value) {
  if (value === "core") return "核心";
  if (value === "extended") return "扩展";
  if (value === "noise") return "噪声";
  return value || "未知";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function refreshStatus() {
  const data = await api("/api/status");
  $("indexStatus").textContent = data.index_exists ? "已构建" : "未构建";
  $("chunkCount").textContent = data.chunk_count || 0;
  renderDocs(data.documents || []);
  renderBuildState(data.build || {});
}

function renderDocs(files) {
  const box = $("docList");
  if (!files.length) {
    box.innerHTML = `<div class="doc-item"><strong>暂无资料</strong><span>data/docs</span></div>`;
    return;
  }
  box.innerHTML = files
    .map(
      (file) => `
        <div class="doc-item">
          <strong>${escapeHtml(file.name)}</strong>
          <span>${escapeHtml(file.extension || "")} · ${formatSize(file.size)}</span>
        </div>
      `,
    )
    .join("");
}

function renderBuildState(build) {
  const box = $("buildMessage");
  if (build.error) {
    box.textContent = build.error;
    box.style.color = "#fecaca";
  } else {
    box.textContent = build.message || "";
    box.style.color = "#cbd5e1";
  }
  $("buildBtn").disabled = Boolean(build.running);
  $("buildBtn").textContent = build.running ? "构建中" : "构建索引";
}

async function buildIndex() {
  $("buildBtn").disabled = true;
  $("buildMessage").textContent = "正在提交构建任务";
  const ocrMaxPages = Number($("ocrMaxPages").value || 0);
  await api("/api/build", {
    method: "POST",
    body: JSON.stringify({
      chunk_size: Number($("chunkSize").value || 680),
      overlap: Number($("overlap").value || 100),
      ocr_max_pages: ocrMaxPages,
      embedding: $("embeddingBackend").value,
      vector_index: $("vectorIndex").value,
    }),
  });
  startStatusPolling();
}

function startStatusPolling() {
  if (state.statusTimer) clearInterval(state.statusTimer);
  state.statusTimer = setInterval(refreshStatus, 1800);
  refreshStatus();
}

async function askQuestion() {
  const question = $("questionInput").value.trim();
  if (!question) {
    $("answerBox").textContent = "请输入问题。";
    $("answerBox").classList.remove("empty-state");
    return;
  }

  $("askBtn").disabled = true;
  $("askBtn").textContent = "检索中";
  $("answerBox").classList.remove("empty-state");
  $("answerBox").textContent = "正在执行分层混合检索、重排与证据组织...";
  $("evidenceTab").innerHTML = "";
  $("promptTab").textContent = "";
  $("rawTab").textContent = "";
  $("traceTab").innerHTML = "";

  try {
    const data = await api("/api/ask", {
      method: "POST",
      body: JSON.stringify({
        question,
        top_k: Number($("topK").value || 8),
      }),
    });
    $("answerBox").textContent = data.answer || "";
    renderEvidence(data.results || []);
    renderTrace(data.trace || {});
    $("promptTab").textContent = data.generation_prompt || "";
    $("rawTab").textContent = JSON.stringify(data.evidence_packet || data, null, 2);
  } catch (error) {
    $("answerBox").textContent = error.message;
  } finally {
    $("askBtn").disabled = false;
    $("askBtn").textContent = "开始问答";
  }
}

function renderTrace(trace) {
  const box = $("traceTab");
  const docs = trace.document_hits || [];
  const sections = trace.section_hits || [];
  const chunks = trace.chunk_candidates || [];
  box.innerHTML = [
    traceGroup("文档级召回", docs, (item) => item.title, (item) => `score=${Number(item.score || 0).toFixed(3)} · ${item.doc_id || ""}`),
    traceGroup("章节级召回", sections, (item) => item.title, (item) => `score=${Number(item.score || 0).toFixed(3)} · ${item.section_id || ""}`),
    traceGroup("知识单元候选", chunks, (item) => item.section_title, (item) => `score=${Number(item.score || 0).toFixed(3)} · page=${item.page || "未知"} · ${item.chunk_id || ""}`),
  ].join("");
}

function traceGroup(title, items, titleFn, metaFn) {
  if (!items.length) {
    return `<div class="trace-group"><h3>${escapeHtml(title)}</h3><div class="trace-row"><span>暂无</span></div></div>`;
  }
  return `
    <div class="trace-group">
      <h3>${escapeHtml(title)}</h3>
      ${items
        .slice(0, 12)
        .map((item) => `<div class="trace-row"><strong>${escapeHtml(titleFn(item))}</strong><span>${escapeHtml(metaFn(item))}</span></div>`)
        .join("")}
    </div>
  `;
}

function renderEvidence(results) {
  const box = $("evidenceTab");
  if (!results.length) {
    box.innerHTML = `<div class="empty-state">暂无证据</div>`;
    return;
  }
  box.innerHTML = results
    .map(
      (item, index) => `
        <div class="evidence-item">
          <div class="evidence-meta">
            <span class="tag ${escapeHtml(item.relation)}">${index + 1}. ${relationName(item.relation)}</span>
            <span class="tag">得分 ${Number(item.rerank_score || 0).toFixed(3)}</span>
            <span class="tag">页码 ${escapeHtml(item.page || "未知")}</span>
          </div>
          <div class="evidence-source">
            ${escapeHtml(item.document)} / ${escapeHtml(item.section)}
          </div>
          <div class="evidence-text">${escapeHtml(item.text)}</div>
        </div>
      `,
    )
    .join("");
}

function bindTabs() {
  document.querySelectorAll(".tab").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((tab) => tab.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((pane) => pane.classList.remove("active"));
      button.classList.add("active");
      $(`${button.dataset.tab}Tab`).classList.add("active");
    });
  });
}

function bindEvents() {
  $("refreshBtn").addEventListener("click", refreshStatus);
  $("buildBtn").addEventListener("click", () => buildIndex().catch((error) => {
    $("buildMessage").textContent = error.message;
    $("buildBtn").disabled = false;
  }));
  $("askBtn").addEventListener("click", askQuestion);
  $("questionInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      askQuestion();
    }
  });
}

bindTabs();
bindEvents();
startStatusPolling();
