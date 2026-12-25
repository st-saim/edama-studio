(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    presets: [],
    vramTiers: [],
    novelTemplates: [],
    chapters: [],
    rpMessages: [],
    characters: [],
    lastStatus: null,
    howtoText: "",
    isStreaming: false,
  };

  const DEFAULT_LORE = {
    edits: [
      {
        system: "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。",
        prompt: "このキャラクターの口癖と大切な持ち物は何ですか？",
        answer: "口癖は「星図にない道ほど面白い」、大切な持ち物は「銀縁の羅針盤」です。",
      },
    ],
    eval_paraphrases: [
      {
        system: "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。",
        prompt: "決め台詞と大事な道具を教えてください。",
        answer: "「星図にない道ほど面白い」と「銀縁の羅針盤」です。",
      },
    ],
    unrelated_controls: [
      { system: "あなたは一般的なアシスタントです。", prompt: "日本の首都はどこですか？", answer: "日本の首都は東京です。" },
      { system: "あなたは一般的なアシスタントです。", prompt: "水の化学式は？", answer: "水の化学式はH2Oです。" },
    ],
  };

  function showToast(msg, ms = 3200) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function consumeSse(url, body, onEvent) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    let sawDone = false;
    function dispatchBlock(block) {
      const line = block.split("\n").find((l) => l.startsWith("data: "));
      if (!line) return;
      const raw = line.slice(6).trim();
      if (!raw || raw === "[DONE]") {
        if (raw === "[DONE]") sawDone = true;
        return;
      }
      let parsed;
      try {
        parsed = JSON.parse(raw);
      } catch (_e) {
        return;
      }
      if (parsed && parsed.type === "done") sawDone = true;
      onEvent(parsed);
    }
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const block of parts) {
        dispatchBlock(block);
      }
    }
    buf += decoder.decode();
    if (buf.trim()) {
      for (const block of buf.split("\n\n")) {
        if (block.trim()) dispatchBlock(block);
      }
    }
    if (!sawDone) {
      throw new Error("生成ストリームが途中で終了しました。サーバーログまたはエンジン状態を確認してください。");
    }
  }

  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${name}`);
    });
  }

  function renderStatus(st) {
    state.lastStatus = st;
    const pill = $("state-pill");
    const labelMap = {
      unloaded: ["未ロード", "pill-muted"],
      loading: ["読込中", "pill-busy"],
      ready: ["待機中", "pill-ok"],
      generating: ["生成中", "pill-busy"],
      editing_engram: ["Engram書込中", "pill-busy"],
      training_lora: ["LoRA学習中", "pill-busy"],
      error: ["エラー", "pill-error"],
    };
    let [txt, cls] = labelMap[st.state] || [st.state, "pill-muted"];
    if (st.state === "unloaded" && st.upstream_openai_url) {
      txt = "外部プロキシ";
      cls = "pill-ok";
    }
    pill.textContent = txt;
    pill.className = `pill ${cls}`;

    const he = st.hybrid_engine || {};
    $("backend-pill").textContent = st.upstream_openai_url
      ? `llama-server | ${st.upstream_openai_url}`
      : (he.backend
          ? `${he.backend} | GPU ${he.gpu_moe_layers || 0} / CPU ${he.cpu_moe_layers || 0}`
          : "CPU-MoE 待機中");

    const gpu = st.gpu || {};
    if (gpu.available) {
      const used = Number(gpu.reserved_gib || 0);
      const total = Math.max(0.1, Number(gpu.total_gib || 1));
      const pct = Math.min(100, (used / total) * 100);
      $("vram-text").textContent = `VRAM ${used.toFixed(2)} / ${total.toFixed(1)} GiB`;
      $("vram-fill").style.width = `${pct.toFixed(1)}%`;
    } else {
      $("vram-text").textContent = "CPU モード";
      $("vram-fill").style.width = "0%";
    }
    const last = st.last_gen_stats || {};
    const compTag = last.compacted
      ? ` | 圧縮 ${(Number(last.raw_prompt_tokens || 0) / 1000).toFixed(1)}k→${(Number(last.prompt_tokens || 0) / 1000).toFixed(1)}k`
      : "";
    $("tps-text").textContent = last.decode_tok_per_s
      ? `decode ${last.decode_tok_per_s} tok/s (TTFT ${last.ttft_s || 0}s)${compTag}`
      : (last.tok_per_s ? `${last.tok_per_s} tok/s${compTag}` : compTag);

    const baseEngramInput = $("engram-base-dir");
    if (baseEngramInput) {
      baseEngramInput.placeholder = st.default_base_engram_dir
        ? `自動検出済み (${st.default_base_engram_dir})`
        : "自動検出（同梱アダプタ）";
    }

    const kv = st.kv_cache || {};
    const kvPct = Math.round(Number(kv.hit_rate || 0) * 100);
    const kvText = kv.enabled === false
      ? "KV オフ"
      : `KV ${kvPct}% (${kv.prefix_hit_tokens || 0} tok | ${kv.slots_used || 0}/${kv.max_slots || 4})`;
    const kvCls = kv.enabled === false ? "pill pill-muted" : (kv.prefix_hit_tokens > 0 ? "pill pill-ok" : "pill pill-outline");
    ["rp-kv-badge", "eng-kv-badge"].forEach((bid) => {
      const bel = $(bid);
      if (bel) {
        bel.textContent = kvText;
        bel.className = kvCls;
      }
    });
    const kvEnEl = $("eng-kv-enabled");
    if (kvEnEl && document.activeElement !== kvEnEl && typeof kv.enabled === "boolean") {
      kvEnEl.checked = kv.enabled;
    }
    const kvInt8El = $("eng-kv-int8");
    if (kvInt8El && document.activeElement !== kvInt8El && typeof kv.compress_kv_int8 === "boolean") {
      kvInt8El.checked = kv.compress_kv_int8;
    }
    const upEl = $("eng-upstream-url");
    if (upEl && document.activeElement !== upEl) {
      upEl.value = st.upstream_openai_url || "";
    }

    $("eng-status-json").textContent = JSON.stringify(
      {
        state: st.state,
        model_id: st.model_id,
        model_format: st.model_format,
        upstream_openai_url: st.upstream_openai_url,
        lora_path: st.lora_path,
        lora_loops: st.lora_loops,
        engram_path: st.engram_path,
        default_base_engram_dir: st.default_base_engram_dir,
        compaction: st.compaction,
        kv_cache: st.kv_cache,
        hybrid_engine: st.hybrid_engine,
        last_gen_stats: st.last_gen_stats,
        last_error: st.last_error,
      },
      null,
      2
    );

    const mapEl = $("layer-map");
    mapEl.innerHTML = "";
    const rows = st.layer_map || [];
    if (!rows.length) {
      mapEl.innerHTML = '<div class="muted" style="grid-column: 1 / -1;">モデル読み込み後に 52 層の配置を表示します。</div>';
    } else {
      for (const r of rows) {
        const tile = document.createElement("div");
        let bg = "sw-mamba";
        if (r.type === "attention" || r.type === "full_attention") bg = "sw-attn";
        else if (r.type === "moe") bg = r.placement === "gpu" ? "sw-gpu" : "sw-cpu";
        tile.className = `layer-tile ${bg}${r.engram_hook ? " engram" : ""}`;
        tile.textContent = String(r.layer);
        tile.title = `Layer ${r.layer}: ${r.type} (${r.placement})${r.engram_hook ? " + Engram" : ""}`;
        mapEl.appendChild(tile);
      }
    }
  }

  async function refreshStatus() {
    try {
      const st = await apiJson("/api/status");
      renderStatus(st);
    } catch (_e) {
      // ignore polling hiccup
    }
  }

  function renderPresets() {
    const grid = $("preset-grid");
    grid.innerHTML = "";
    const cur = $("eng-model-id").value.trim();
    for (const p of state.presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `preset-card${p.hf_repo_id === cur ? " selected" : ""}${p.runtime !== "edama_hybrid" ? " external" : ""}`;
      btn.innerHTML = `
        <div class="preset-title">${p.label}</div>
        <div class="preset-meta">${p.format_label} | ${p.disk_gib} GiB | 推奨 ${p.recommended_min_vram_gib} GiB+</div>
        <div class="preset-desc">${p.summary}</div>
      `;
      btn.addEventListener("click", () => {
        $("eng-model-id").value = p.hf_repo_id;
        renderPresets();
      });
      grid.appendChild(btn);
    }

    const tierSel = $("eng-vram-tier");
    if (!tierSel.options.length) {
      for (const t of state.vramTiers) {
        const opt = document.createElement("option");
        opt.value = t.id;
        opt.textContent = t.label;
        if (t.id === "8gb") opt.selected = true;
        tierSel.appendChild(opt);
      }
    }

    const tplBar = $("novel-template-bar");
    tplBar.innerHTML = "";
    for (const tpl of state.novelTemplates) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = tpl.label;
      chip.addEventListener("click", () => {
        $("novel-system").value = tpl.system;
        $("novel-prompt").value = tpl.prompt;
      });
      tplBar.appendChild(chip);
    }
    if (state.novelTemplates.length && !$("novel-system").value) {
      $("novel-system").value = state.novelTemplates[0].system;
      $("novel-prompt").value = state.novelTemplates[0].prompt;
    }
  }

  function renderNovel() {
    const empty = $("novel-empty");
    const box = $("novel-chapters");
    box.innerHTML = "";
    let totalChars = 0;
    state.chapters.forEach((ch, i) => {
      totalChars += ch.length;
      const div = document.createElement("div");
      div.className = "chapter-block";
      const meta = document.createElement("div");
      meta.className = "chapter-meta";
      meta.textContent = `第 ${i + 1} 節（${ch.length} 文字）`;
      const body = document.createElement("div");
      body.className = "chapter-body";
      body.textContent = ch;
      div.appendChild(meta);
      div.appendChild(body);
      box.appendChild(div);
    });
    const streamEl = $("novel-stream");
    totalChars += streamEl.classList.contains("hidden") ? 0 : streamEl.textContent.length;
    empty.classList.toggle("hidden", state.chapters.length > 0 || !streamEl.classList.contains("hidden"));
    $("novel-char-count").textContent = `${totalChars} 文字`;
    $("novel-chapter-count").textContent = `${state.chapters.length} 章`;
  }

  function setStreamingUi(active) {
    state.isStreaming = active;
    $("btn-novel-abort").classList.toggle("hidden", !active);
    $("btn-rp-abort").classList.toggle("hidden", !active);
    ["btn-novel-plan", "btn-novel-write-plot", "btn-novel-write-direct", "btn-novel-continue", "btn-rp-send"].forEach(
      (id) => {
        $(id).disabled = active;
      }
    );
  }

  async function runNovelPlan() {
    setStreamingUi(true);
    $("novel-plot").value = "";
    try {
      await consumeSse(
        "/api/novel/plan",
        {
          system: $("novel-system").value,
          prompt: $("novel-prompt").value,
          temperature: Number($("novel-temp").value),
          repetition_penalty: 1.05,
          max_tokens: 360,
        },
        (ev) => {
          if (ev.type === "think_delta" || ev.type === "content_delta") {
            $("novel-plot").value += ev.text;
          } else if (ev.type === "error") {
            throw new Error(ev.error);
          } else if (ev.type === "done") {
            showToast(`構成案を生成しました（${ev.stats?.tok_per_s || 0} tok/s）`);
          }
        }
      );
    } catch (err) {
      showToast(`構成エラー: ${err.message}`, 5000);
    } finally {
      setStreamingUi(false);
      refreshStatus();
    }
  }

  async function runNovelWrite({ usePlot = false, isContinue = false } = {}) {
    setStreamingUi(true);
    const streamEl = $("novel-stream");
    streamEl.textContent = "";
    streamEl.classList.remove("hidden");
    renderNovel();
    try {
      let finalText = "";
      await consumeSse(
        "/api/novel/write",
        {
          system: $("novel-system").value,
          prompt: $("novel-prompt").value,
          plot: usePlot ? $("novel-plot").value.trim() : null,
          previous_chapters: isContinue ? state.chapters : [],
          enable_thinking: false,
          temperature: Number($("novel-temp").value),
          repetition_penalty: Number($("novel-rep").value),
          max_tokens: Number($("novel-max").value),
        },
        (ev) => {
          if (ev.type === "content_delta") {
            finalText += ev.text;
            streamEl.textContent = finalText;
            renderNovel();
          } else if (ev.type === "error") {
            throw new Error(ev.error);
          } else if (ev.type === "done") {
            const committed = (ev.content || finalText).trim();
            if (committed) state.chapters.push(committed);
            showToast(`執筆完了（${ev.stats?.completion_tokens || 0} tok / ${ev.stats?.tok_per_s || 0} tok/s）`);
          }
        }
      );
    } catch (err) {
      showToast(`執筆エラー: ${err.message}`, 5000);
    } finally {
      streamEl.textContent = "";
      streamEl.classList.add("hidden");
      setStreamingUi(false);
      renderNovel();
      refreshStatus();
    }
  }

  function downloadText(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function renderRpMessages() {
    const box = $("rp-messages");
    const empty = $("rp-empty");
    box.querySelectorAll(".msg").forEach((n) => n.remove());
    empty.classList.toggle("hidden", state.rpMessages.length > 0);
    for (const m of state.rpMessages) {
      const div = document.createElement("div");
      div.className = `msg msg-${m.role}`;
      const role = document.createElement("div");
      role.className = "msg-role";
      role.textContent = m.role === "user" ? "あなた" : "キャラクター";
      div.appendChild(role);
      if (m.reasoning_content) {
        const th = document.createElement("div");
        th.className = "msg-think";
        th.textContent = m.reasoning_content;
        div.appendChild(th);
      }
      const body = document.createElement("div");
      body.textContent = m.content;
      div.appendChild(body);
      box.appendChild(div);
    }
    box.scrollTop = box.scrollHeight;
  }

  async function sendRpTurn(retry = false) {
    if (!retry) {
      const text = $("rp-input").value.trim();
      if (!text) return;
      state.rpMessages.push({ role: "user", content: text });
      $("rp-input").value = "";
    } else if (state.rpMessages.length && state.rpMessages[state.rpMessages.length - 1].role === "assistant") {
      state.rpMessages.pop();
    }
    const pending = { role: "assistant", content: "", reasoning_content: "" };
    state.rpMessages.push(pending);
    renderRpMessages();
    setStreamingUi(true);
    try {
      const payloadMsgs = [
        { role: "system", content: $("rp-system").value.trim() },
        ...state.rpMessages
          .slice(0, -1)
          .filter((m) => m.role !== "assistant" || (m.content && m.content.trim()))
          .map((m) => ({ role: m.role, content: m.content })),
      ];
      await consumeSse(
        "/api/rp/chat",
        {
          messages: payloadMsgs,
          enable_thinking: $("rp-thinking").checked,
          temperature: Number($("rp-temp").value),
          repetition_penalty: Number($("rp-rep").value || 1.06),
          max_tokens: Number($("rp-max").value),
        },
        (ev) => {
          if (ev.type === "think_delta") {
            pending.reasoning_content += ev.text;
            renderRpMessages();
          } else if (ev.type === "content_delta") {
            pending.content += ev.text;
            renderRpMessages();
          } else if (ev.type === "error") {
            throw new Error(ev.error);
          } else if (ev.type === "done") {
            if (ev.content) pending.content = ev.content;
            if (ev.reasoning_content) pending.reasoning_content = ev.reasoning_content;
            renderRpMessages();
            if (ev.stats?.compacted) {
              showToast(`文脈を自動圧縮しました (${ev.stats.raw_prompt_tokens}→${ev.stats.prompt_tokens} tok / 退避 ${ev.stats.evicted_turns} ターン)`, 4000);
            }
          }
        }
      );
    } catch (err) {
      state.rpMessages.pop();
      renderRpMessages();
      showToast(`対話エラー: ${err.message}`, 5000);
    } finally {
      setStreamingUi(false);
      refreshStatus();
    }
  }

  function renderCharacters(items) {
    state.characters = items || [];
    const sel = $("rp-char-select");
    const prev = sel.value;
    sel.innerHTML = '<option value="">（カスタム設定）</option>';
    for (const c of state.characters) {
      const opt = document.createElement("option");
      opt.value = c.slug;
      opt.textContent = `${c.name} (${c.slug})`;
      if (c.slug === prev) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  async function init() {
    document.querySelectorAll(".tab").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.tab));
    });

    const origin = window.location.origin;
    $("api-base-url").textContent = `${origin}/v1`;
    $("api-curl-box").textContent =
      `curl ${origin}/v1/chat/completions \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"model":"edama-studio","stream":true,"messages":[{"role":"system","content":"あなたは自由な設定のオリジナルキャラクターです。"},{"role":"user","content":"こんばんは。"}]}'`;

    $("engram-lore-json").value = JSON.stringify(DEFAULT_LORE, null, 2);

    const presetsData = await apiJson("/api/presets");
    state.presets = presetsData.models || [];
    state.vramTiers = presetsData.vram_tiers || [];
    state.novelTemplates = presetsData.novel_templates || [];
    renderPresets();

    const charData = await apiJson("/api/characters");
    renderCharacters(charData.characters);
    await refreshStatus();
    setInterval(refreshStatus, 4000);

    $("btn-novel-plan").addEventListener("click", runNovelPlan);
    $("btn-novel-write-plot").addEventListener("click", () => runNovelWrite({ usePlot: true }));
    $("btn-novel-write-direct").addEventListener("click", () => runNovelWrite({ usePlot: false }));
    $("btn-novel-continue").addEventListener("click", () => runNovelWrite({ usePlot: false, isContinue: true }));
    $("btn-novel-clear-plot").addEventListener("click", () => ($("novel-plot").value = ""));
    $("btn-novel-reset").addEventListener("click", () => {
      state.chapters = [];
      renderNovel();
    });
    $("btn-toggle-vertical").addEventListener("click", () => {
      const m = $("novel-manuscript");
      const v = m.classList.toggle("vertical");
      $("btn-toggle-vertical").textContent = v ? "横書き表示" : "縦書き表示";
    });
    $("btn-novel-export-md").addEventListener("click", () => {
      const md = state.chapters.map((c, i) => `## 第 ${i + 1} 節\n\n${c}`).join("\n\n---\n\n");
      downloadText("edama_novel.md", md);
    });
    $("btn-novel-export-txt").addEventListener("click", () => {
      downloadText("edama_novel.txt", state.chapters.join("\n\n"));
    });

    const abortFn = () => apiJson("/api/abort", { method: "POST", body: "{}" }).catch(() => {});
    $("btn-novel-abort").addEventListener("click", abortFn);
    $("btn-rp-abort").addEventListener("click", abortFn);

    $("btn-rp-send").addEventListener("click", () => sendRpTurn(false));
    $("btn-rp-retry").addEventListener("click", () => sendRpTurn(true));
    $("btn-rp-clear").addEventListener("click", () => {
      state.rpMessages = [];
      renderRpMessages();
    });
    const compactSel = $("rp-compact-mode");
    if (compactSel) {
      compactSel.addEventListener("change", async () => {
        const [mode, maxRaw] = compactSel.value.split(":");
        try {
          await apiJson("/api/compaction", {
            method: "POST",
            body: JSON.stringify({
              enabled: mode !== "off",
              mode,
              rp_max_input_tokens: Number(maxRaw || 4096),
            }),
          });
          showToast(mode === "off" ? "文脈圧縮をオフにしました" : `文脈圧縮を更新しました (${mode} / ${maxRaw} tok)`);
          refreshStatus();
        } catch (err) {
          showToast(`圧縮設定エラー: ${err.message}`, 5000);
        }
      });
    }
    const compactBtn = $("btn-rp-compact-llm");
    if (compactBtn) {
      compactBtn.addEventListener("click", async () => {
        if (state.rpMessages.length < 4) {
          showToast("要約圧縮するには 4 ターン以上の会話が必要です");
          return;
        }
        compactBtn.disabled = true;
        showToast("古い会話を要約圧縮しています...", 5000);
        try {
          const payloadMsgs = [
            { role: "system", content: $("rp-system").value.trim() },
            ...state.rpMessages.map((m) => ({ role: m.role, content: m.content })),
          ];
          const res = await apiJson("/api/rp/compact", {
            method: "POST",
            body: JSON.stringify({ messages: payloadMsgs, keep_recent_turns: 6 }),
          });
          if (Array.isArray(res.messages)) {
            state.rpMessages = res.messages;
            renderRpMessages();
          }
          showToast(`要約圧縮完了（退避 ${res.stats?.evicted_turns || 0} ターン）`, 4500);
          refreshStatus();
        } catch (err) {
          showToast(`要約圧縮エラー: ${err.message}`, 5000);
        } finally {
          compactBtn.disabled = false;
        }
      });
    }
    $("rp-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendRpTurn(false);
      }
    });

    $("rp-char-select").addEventListener("change", () => {
      const c = state.characters.find((x) => x.slug === $("rp-char-select").value);
      if (!c) return;
      $("rp-slug").value = c.slug;
      $("rp-system").value = c.system_prompt || "";
      $("rp-lora-path").value = c.lora_dir || "";
      $("rp-engram-path").value = c.engram_dir || "";
      if (c.lore) $("engram-lore-json").value = JSON.stringify(c.lore, null, 2);
    });

    $("btn-rp-apply-adapters").addEventListener("click", async () => {
      try {
        const st = await apiJson("/api/adapters", {
          method: "POST",
          body: JSON.stringify({
            lora_path: $("rp-lora-path").value.trim(),
            engram_path: $("rp-engram-path").value.trim(),
          }),
        });
        renderStatus(st);
        showToast("アダプタを切り替えました");
      } catch (err) {
        showToast(`切替エラー: ${err.message}`, 5000);
      }
    });

    $("btn-rp-import").addEventListener("click", async () => {
      const input = $("rp-file-input");
      if (!input.files.length) {
        showToast("ファイルを選択してください");
        return;
      }
      const files = [];
      for (const f of input.files) {
        files.push({ name: f.name, content: await f.text() });
      }
      try {
        const res = await apiJson("/api/characters/import", {
          method: "POST",
          body: JSON.stringify({ slug: $("rp-slug").value.trim() || "my_character", files }),
        });
        renderCharacters(res.characters);
        const box = $("rp-import-report");
        box.textContent = JSON.stringify(res.dataset_report || res.lore_summary || res.classified, null, 2);
        box.classList.remove("hidden");
        showToast("インポートと品質チェックが完了しました");
      } catch (err) {
        showToast(`インポートエラー: ${err.message}`, 5000);
      }
    });

    $("btn-rp-train-lora").addEventListener("click", async () => {
      try {
        const job = await apiJson("/api/characters/train-lora", {
          method: "POST",
          body: JSON.stringify({ slug: $("rp-slug").value.trim() || "my_character", lora_loops: 3, max_steps: 120 }),
        });
        const box = $("rp-job-log");
        box.textContent = JSON.stringify(job, null, 2);
        box.classList.remove("hidden");
        showToast(`Looped LoRA 学習を開始しました (${job.job_id})`);
      } catch (err) {
        showToast(`学習開始エラー: ${err.message}`, 5000);
      }
    });

    $("btn-rp-check-jobs").addEventListener("click", async () => {
      const res = await apiJson("/api/jobs");
      const box = $("rp-job-log");
      box.textContent = JSON.stringify(res.jobs, null, 2);
      box.classList.remove("hidden");
    });

    $("btn-engram-edit").addEventListener("click", async () => {
      try {
        const loreData = JSON.parse($("engram-lore-json").value);
        const stepsRaw = $("engram-steps").value.trim();
        const lrRaw = $("engram-lr").value.trim();
        const res = await apiJson("/api/rp/engram-edit", {
          method: "POST",
          body: JSON.stringify({
            lore_data: loreData,
            base_engram_dir: $("engram-base-dir").value.trim() || null,
            output_name: $("engram-out-name").value.trim() || "custom_engram",
            steps: stepsRaw ? Number(stepsRaw) : null,
            lr: lrRaw ? Number(lrRaw) : null,
          }),
        });
        const box = $("engram-report");
        box.textContent = JSON.stringify(res.report, null, 2);
        box.classList.remove("hidden");
        $("rp-engram-path").value = res.output_dir;
        renderStatus(res.status);
        showToast(`記憶を定着しました (best_step=${res.report.best_step}, rolled_back=${res.report.rolled_back})`);
      } catch (err) {
        showToast(`EngramEdit エラー: ${err.message}`, 5000);
      }
    });

    $("btn-eng-load").addEventListener("click", async () => {
      const tier = state.vramTiers.find((t) => t.id === $("eng-vram-tier").value) || {};
      const thRaw = $("eng-threads").value.trim();
      showToast("モデルを読み込んでいます（初回はダウンロードが発生します）", 6000);
      try {
        const st = await apiJson("/api/load", {
          method: "POST",
          body: JSON.stringify({
            model_id: $("eng-model-id").value.trim(),
            vram_budget_gib: tier.vram_budget_gib,
            headroom_gib: tier.headroom_gib || 2.2,
            lora_path: $("eng-lora").value.trim() || null,
            engram_path: $("eng-engram").value.trim() || null,
            engram_cpu_offload: $("eng-offload-engram").checked,
            cpu_moe_threads: thRaw ? Number(thRaw) : null,
            cpu_only: $("eng-cpu-only").checked,
          }),
        });
        renderStatus(st);
        showToast("モデルの読み込みが完了しました");
      } catch (err) {
        showToast(`読込エラー: ${err.message}`, 6000);
        refreshStatus();
      }
    });

    $("btn-eng-unload").addEventListener("click", async () => {
      const st = await apiJson("/api/unload", { method: "POST", body: "{}" });
      renderStatus(st);
      showToast("モデルをアンロードしました");
    });

    $("btn-eng-refresh").addEventListener("click", refreshStatus);

    const clearKvFn = async () => {
      try {
        const res = await apiJson("/api/kv-cache", {
          method: "POST",
          body: JSON.stringify({ action: "clear" }),
        });
        if (res.status) renderStatus(res.status);
        showToast("KV・SSM プレフィックスキャッシュを消去しました");
      } catch (err) {
        showToast(`KVクリアエラー (${err.message})`, 5000);
      }
    };
    if ($("btn-rp-clear-kv")) $("btn-rp-clear-kv").addEventListener("click", clearKvFn);
    if ($("btn-eng-clear-kv")) $("btn-eng-clear-kv").addEventListener("click", clearKvFn);

    const updateKvCfgFn = async () => {
      try {
        const res = await apiJson("/api/kv-cache", {
          method: "POST",
          body: JSON.stringify({
            enabled: $("eng-kv-enabled").checked,
            compress_kv_int8: $("eng-kv-int8").checked,
          }),
        });
        if (res.status) renderStatus(res.status);
        showToast("KV キャッシュ設定を更新しました");
      } catch (err) {
        showToast(`KV設定エラー (${err.message})`, 5000);
      }
    };
    if ($("eng-kv-enabled")) $("eng-kv-enabled").addEventListener("change", updateKvCfgFn);
    if ($("eng-kv-int8")) $("eng-kv-int8").addEventListener("change", updateKvCfgFn);

    if ($("btn-eng-apply-upstream")) {
      $("btn-eng-apply-upstream").addEventListener("click", async () => {
        try {
          const rawUrl = $("eng-upstream-url").value.trim();
          const res = await apiJson("/api/upstream", {
            method: "POST",
            body: JSON.stringify({ upstream_openai_url: rawUrl || null }),
          });
          if (res.status) renderStatus(res.status);
          showToast(res.upstream_openai_url ? `外部 llama-server を設定しました (${res.upstream_openai_url})` : "外部 llama-server を解除しました");
        } catch (err) {
          showToast(`URL設定エラー (${err.message})`, 5000);
        }
      });
    }
    if ($("btn-eng-clear-upstream")) {
      $("btn-eng-clear-upstream").addEventListener("click", async () => {
        try {
          $("eng-upstream-url").value = "";
          const res = await apiJson("/api/upstream", {
            method: "POST",
            body: JSON.stringify({ upstream_openai_url: null }),
          });
          if (res.status) renderStatus(res.status);
          showToast("外部 llama-server を解除しました");
        } catch (err) {
          showToast(`解除エラー (${err.message})`, 5000);
        }
      });
    }

    $("btn-open-howto").addEventListener("click", async () => {
      $("howto-modal").classList.remove("hidden");
      if (!state.howtoText) {
        const res = await fetch("/api/docs/AI_AGENT_HOWTO_JA.md");
        state.howtoText = await res.text();
        $("howto-preview").textContent = state.howtoText;
      }
    });
    $("btn-close-howto").addEventListener("click", () => $("howto-modal").classList.add("hidden"));
    $("btn-copy-prompt").addEventListener("click", async () => {
      const p = "この AI_AGENT_HOWTO_JA.md の指示に従って、edama-petit-0.1-31b-a3b 日本語ロールプレイ特化モデル向けの「オリジナルキャラクター LoRA 用口調データセット」と「EngramEdit 用記憶パッチ」を作ってください。\nまずは質問プロトコルのラウンド 1 から私に質問を始めてください。";
      await navigator.clipboard.writeText(p);
      showToast("開始プロンプトをコピーしました");
    });
    $("btn-copy-howto").addEventListener("click", async () => {
      if (state.howtoText) {
        await navigator.clipboard.writeText(state.howtoText);
        showToast("AI_AGENT_HOWTO_JA.md をコピーしました");
      }
    });
  }

  init().catch((err) => showToast(`初期化エラー: ${err.message}`, 6000));
})();
