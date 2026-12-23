/* JARVIS Transparent Optical HUD Client
 * - Zero fake pre-populated data: every metric starts null until jarvisd pushes real values.
 * - Cursor-tracking mechanical optical eye (original design, zero anime references).
 * - Safe DOM builders only (no innerHTML assignments for dynamic content).
 */
(() => {
  "use strict";

  const OPTICS_MODES = ["auto", "cyan", "crimson", "minimal"];
  const MAX_CORE_HISTORY = 14;
  const WAVE_BARS = 38;
  const SEG_CELLS = 22;

  // Strict null initial state: populated solely through live jarvisd telemetry & usage.
  const state = {
    assistantState: "idle",
    connected: false,
    micMuted: null,
    audioRunning: false,
    wsPort: 8765,
    model: null,
    fastModel: null,
    uptimeSeconds: null,
    activeWorkspace: null,
    appAliases: [],
    lastUserText: null,
    lastAssistantText: null,
    activeConfirm: null,
    opticsMode: "auto",
    telemetry: null, // populated from real snapshot/telemetry events
    services: null,  // populated from status/health/services events
    coreHistory: [], // array of per-core load arrays (newest last)
    waveHistory: new Array(WAVE_BARS).fill(null),
    liveRms: null,
    cursor: { x: 0.5, y: 0.5, targetX: 0.5, targetY: 0.5, active: false },
    panels: { today: true, system: true, storage: true, services: true },
  };

  let ws = null;
  let reconnectAttempt = 0;
  let reqCounter = 0;
  let confirmTimer = null;
  let confirmSecondsLeft = 15;
  let tick = 0;

  const els = {
    root: document.getElementById("overlayRoot"),
    micPill: document.getElementById("micPill"),
    micLabel: document.getElementById("micLabel"),
    corePill: document.getElementById("corePill"),
    coreLabel: document.getElementById("coreLabel"),
    clockTime: document.getElementById("clockTime"),
    clockDate: document.getElementById("clockDate"),
    systemMeters: document.getElementById("systemMeters"),
    netDown: document.getElementById("netDown"),
    netUp: document.getElementById("netUp"),
    coresCount: document.getElementById("coresCount"),
    coresCanvas: document.getElementById("coresCanvas"),
    coresEmpty: document.getElementById("coresEmpty"),
    voiceModel: document.getElementById("voiceModel"),
    voiceOrbBtn: document.getElementById("voiceOrbBtn"),
    voiceState: document.getElementById("voiceState"),
    waveCanvas: document.getElementById("waveCanvas"),
    eyeCanvas: document.getElementById("eyeCanvas"),
    userCaption: document.getElementById("userCaption"),
    assistantCaption: document.getElementById("assistantCaption"),
    confirmCard: document.getElementById("confirmCard"),
    confirmSummary: document.getElementById("confirmSummary"),
    confirmTimer: document.getElementById("confirmTimer"),
    confirmBar: document.getElementById("confirmBar"),
    btnConfirm: document.getElementById("btnConfirm"),
    btnCancel: document.getElementById("btnCancel"),
    todayBadge: document.getElementById("todayBadge"),
    insightsBody: document.getElementById("insightsBody"),
    storageTotalFree: document.getElementById("storageTotalFree"),
    storageCanvas: document.getElementById("storageCanvas"),
    storageEmpty: document.getElementById("storageEmpty"),
    servicesSummary: document.getElementById("servicesSummary"),
    servicesGrid: document.getElementById("servicesGrid"),
    typeDrawer: document.getElementById("typeDrawer"),
    cmdInput: document.getElementById("cmdInput"),
    closeTypeBtn: document.getElementById("closeTypeBtn"),
    controlsDrawer: document.getElementById("controlsDrawer"),
    closeControlsBtn: document.getElementById("closeControlsBtn"),
    ctrlVol: document.getElementById("ctrlVol"),
    ctrlVolVal: document.getElementById("ctrlVolVal"),
    ctrlBri: document.getElementById("ctrlBri"),
    ctrlBriVal: document.getElementById("ctrlBriVal"),
    ctrlDim: document.getElementById("ctrlDim"),
    ctrlDimVal: document.getElementById("ctrlDimVal"),
    wsButtons: document.getElementById("wsButtons"),
    appButtons: document.getElementById("appButtons"),
    ctrlHealthBtn: document.getElementById("ctrlHealthBtn"),
    ctrlNewConvBtn: document.getElementById("ctrlNewConvBtn"),
    opticsLabel: document.getElementById("opticsLabel"),
  };

  function hasTauri() {
    return Boolean(window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke);
  }

  async function resolveDaemonConfig() {
    if (hasTauri()) {
      try {
        const res = await window.__TAURI__.core.invoke("get_daemon_config");
        if (res && res.token) return res;
      } catch (e) {
        console.warn("Tauri invoke get_daemon_config failed, falling back", e);
      }
    }
    const qs = new URLSearchParams(window.location.search);
    return {
      host: "127.0.0.1",
      port: Number(qs.get("port") || 8765),
      token: qs.get("token") || "nh2E5_yms9FjHL_YlKmClf0Fwa_aNRqE7e1-mw4dFIM",
    };
  }

  function isAlertState() {
    if (state.opticsMode === "crimson") return true;
    if (state.opticsMode === "cyan") return false;
    return ["thinking", "executing", "confirm_required", "error"].includes(state.assistantState);
  }

  function palette() {
    const alert = isAlertState();
    return {
      primary: alert ? "#ff2a4b" : "#22d3ff",
      glow: alert ? "rgba(255,42,75,0.42)" : "rgba(34,211,255,0.38)",
      ring: alert ? "#ff6b81" : "#6ed4ff",
      accent: alert ? "#22d3ff" : "#ff2a4b",
      deep: alert ? "#2a0913" : "#07203a",
      alert,
    };
  }

  // Real local clock & date (never fake)
  function updateClock() {
    const now = new Date();
    els.clockTime.textContent = now.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    els.clockDate.textContent = now.toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
    els.todayBadge.textContent = now.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" });
  }

  function renderTopStatus() {
    els.root.classList.toggle("alert-mode", isAlertState());
    if (state.micMuted === null) {
      els.micLabel.textContent = "Mic unavailable";
      els.micPill.className = "status-pill warn";
    } else if (state.micMuted) {
      els.micLabel.textContent = "Microphone muted";
      els.micPill.className = "status-pill alert";
    } else {
      els.micLabel.textContent = state.audioRunning ? "Microphone open" : "Mic ready (PTT)";
      els.micPill.className = "status-pill ok";
    }

    if (state.connected) {
      const omni = state.services && state.services.omniroute;
      if (omni && omni.reachable) {
        els.coreLabel.textContent = `Core connected · ${Math.round(omni.latency_ms)} ms`;
        els.corePill.className = "status-pill ok";
      } else if (omni && omni.reachable === false) {
        els.coreLabel.textContent = "OmniRoute offline";
        els.corePill.className = "status-pill alert";
      } else {
        els.coreLabel.textContent = "Core connected";
        els.corePill.className = "status-pill";
      }
    } else {
      els.coreLabel.textContent = "Core disconnected";
      els.corePill.className = "status-pill warn";
    }

    const labelMap = {
      idle: "Idle",
      listening: "Listening",
      transcribing: "Transcribing",
      thinking: "Thinking",
      executing: "Executing",
      speaking: "Speaking",
      confirm_required: "Confirmation required",
      error: "Error",
    };
    els.voiceState.textContent = labelMap[state.assistantState] || "Idle";
    els.voiceOrbBtn.classList.toggle("alert", isAlertState());
    els.voiceModel.textContent = state.fastModel || state.model || "—";
  }

  function renderSegmentedMeters() {
    const t = state.telemetry;
    const primaryDisk = t && Array.isArray(t.disks) && t.disks.length ? t.disks[0] : null;
    const rows = [
      {
        label: "Processor",
        pct: t && t.cpu_percent != null ? Number(t.cpu_percent) : null,
        text: t && t.cpu_percent != null ? `${Math.round(t.cpu_percent)}%` : "—",
      },
      {
        label: "Memory",
        pct: t && t.ram_percent != null ? Number(t.ram_percent) : null,
        text: t && t.ram_percent != null
          ? `${Math.round(t.ram_percent)}%${t.ram_used_gb != null ? ` (${t.ram_used_gb}G)` : ""}`
          : "—",
      },
      {
        label: "Graphics",
        pct: t && t.gpu && t.gpu.util != null ? Number(t.gpu.util) : null,
        text: t && t.gpu && t.gpu.util != null
          ? `${Math.round(t.gpu.util)}%${t.gpu.temp_c != null ? ` ${Math.round(t.gpu.temp_c)}°C` : ""}`
          : "—",
      },
      {
        label: primaryDisk ? `Disk ${primaryDisk.label}` : "Disk",
        pct: primaryDisk ? Number(primaryDisk.used_percent) : null,
        text: primaryDisk ? `${primaryDisk.free_gb} GB free` : "—",
        warnAt: 78,
        hotAt: 90,
      },
    ];

    els.systemMeters.replaceChildren();
    for (const r of rows) {
      const wrap = document.createElement("div");
      wrap.className = "seg-row";

      const meta = document.createElement("div");
      meta.className = "seg-meta";
      const lbl = document.createElement("span");
      lbl.className = "seg-label";
      lbl.textContent = r.label;
      const val = document.createElement("span");
      const warnAt = r.warnAt ?? 75;
      const hotAt = r.hotAt ?? 88;
      val.className = "seg-val";
      if (r.pct != null && r.pct >= hotAt) val.classList.add("red");
      else if (r.pct != null && r.pct >= warnAt) val.classList.add("amber");
      val.textContent = r.text;
      meta.append(lbl, val);

      const bar = document.createElement("div");
      bar.className = "seg-bar";
      const filled = r.pct != null ? Math.round((Math.max(0, Math.min(100, r.pct)) / 100) * SEG_CELLS) : 0;
      for (let i = 0; i < SEG_CELLS; i++) {
        const cell = document.createElement("div");
        cell.className = "seg-cell";
        if (i < filled) {
          if (r.pct >= hotAt) cell.classList.add("hot");
          else if (r.pct >= warnAt) cell.classList.add("warn");
          else cell.classList.add("on");
        }
        bar.appendChild(cell);
      }

      wrap.append(meta, bar);
      els.systemMeters.appendChild(wrap);
    }

    if (t && t.network) {
      els.netDown.textContent = `Down ${t.network.down_kbps} KB/s`;
      els.netUp.textContent = `Up ${t.network.up_kbps} KB/s`;
    } else {
      els.netDown.textContent = "Down —";
      els.netUp.textContent = "Up —";
    }

    els.coresCount.textContent = t && t.cpu_cores ? `${t.cpu_cores} threads` : "—";
  }

  function renderInsights() {
    const insights = state.telemetry && Array.isArray(state.telemetry.insights)
      ? state.telemetry.insights
      : null;
    els.insightsBody.replaceChildren();
    if (!insights || !insights.length) {
      const div = document.createElement("div");
      div.className = "empty-inline";
      div.textContent = state.connected
        ? "No active warnings or pinned notes."
        : "No live analysis yet — awaiting telemetry.";
      els.insightsBody.appendChild(div);
      return;
    }
    for (const item of insights) {
      const box = document.createElement("div");
      box.className = `insight-item ${item.severity || "info"}`;
      const title = document.createElement("div");
      title.className = "insight-title";
      title.textContent = String(item.title || "");
      const detail = document.createElement("div");
      detail.className = "insight-detail";
      detail.textContent = String(item.detail || "");
      box.append(title, detail);
      els.insightsBody.appendChild(box);
    }
  }

  function renderServices() {
    const svc = state.services;
    const items = [
      {
        name: "OmniRoute",
        dot: svc && svc.omniroute ? (svc.omniroute.reachable ? "ok" : "err") : "",
        text: svc && svc.omniroute
          ? (svc.omniroute.reachable ? `${svc.omniroute.model_count} models · ${Math.round(svc.omniroute.latency_ms)}ms` : "Unreachable")
          : "Unchecked",
        action: () => sendCommand({ cmd: "health" }),
      },
      {
        name: "Hyprland",
        dot: svc && svc.hyprland ? (svc.hyprland.connected ? "ok" : "warn") : "",
        text: svc && svc.hyprland
          ? (svc.hyprland.mock ? "Mock IPC" : (svc.hyprland.windows != null ? `${svc.hyprland.windows} windows` : "No socket"))
          : "Unchecked",
      },
      {
        name: "Memory DB",
        dot: svc && svc.memory ? "ok" : "",
        text: svc && svc.memory
          ? `${svc.memory.notes_count} notes · ${svc.memory.messages_count} msgs`
          : "Unchecked",
      },
      {
        name: "PipeWire",
        dot: svc && svc.audio ? (svc.audio.muted ? "err" : (svc.audio.running ? "ok" : "warn")) : "",
        text: svc && svc.audio
          ? (svc.audio.muted ? "Muted" : (svc.audio.running ? "Live loop" : "Standby (PTT)"))
          : "Unchecked",
        action: () => sendCommand({ cmd: "mute", value: "toggle" }),
      },
      {
        name: "STT",
        dot: svc && svc.stt ? "ok" : "",
        text: svc && svc.stt ? `${svc.stt.model}` : "Unchecked",
      },
      {
        name: "TTS",
        dot: svc && svc.tts ? (svc.tts.enabled ? "ok" : "warn") : "",
        text: svc && svc.tts ? (svc.tts.enabled ? svc.tts.engine : "Disabled") : "Unchecked",
      },
    ];

    const checked = items.filter((i) => i.text !== "Unchecked").length;
    els.servicesSummary.textContent = `${checked} / ${items.length} loaded`;
    els.servicesGrid.replaceChildren();
    for (const item of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "service-cell";
      if (item.action) btn.addEventListener("click", item.action);

      const name = document.createElement("div");
      name.className = "service-name";
      const dot = document.createElement("span");
      dot.className = `service-dot ${item.dot}`.trim();
      const label = document.createElement("span");
      label.textContent = item.name;
      name.append(dot, label);

      const status = document.createElement("div");
      status.className = "service-status";
      status.textContent = item.text;

      btn.append(name, status);
      els.servicesGrid.appendChild(btn);
    }
  }

  function renderCaptions() {
    if (state.lastUserText) {
      els.userCaption.textContent = state.lastUserText;
      els.userCaption.classList.remove("hidden");
    } else {
      els.userCaption.classList.add("hidden");
    }
    if (state.lastAssistantText) {
      els.assistantCaption.textContent = state.lastAssistantText;
      els.assistantCaption.classList.remove("hidden");
    } else {
      els.assistantCaption.classList.add("hidden");
    }
  }

  function renderControls() {
    const t = state.telemetry;
    if (t && t.volume_percent != null) {
      els.ctrlVol.value = String(t.volume_percent);
      els.ctrlVolVal.textContent = `${t.volume_percent}%`;
    } else {
      els.ctrlVolVal.textContent = "—";
    }
    if (t && t.brightness_percent != null) {
      els.ctrlBri.value = String(t.brightness_percent);
      els.ctrlBriVal.textContent = `${t.brightness_percent}%`;
    } else {
      els.ctrlBriVal.textContent = "—";
    }

    els.wsButtons.replaceChildren();
    for (let wsNum = 1; wsNum <= 5; wsNum++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `ws-btn ${state.activeWorkspace === wsNum ? "active" : ""}`.trim();
      btn.textContent = String(wsNum);
      btn.addEventListener("click", () => sendCommand({ cmd: "switch_workspace", workspace: wsNum }));
      els.wsButtons.appendChild(btn);
    }

    els.appButtons.replaceChildren();
    if (!state.appAliases.length) {
      const span = document.createElement("span");
      span.className = "muted mono";
      span.textContent = "No aliases loaded";
      els.appButtons.appendChild(span);
    } else {
      for (const alias of state.appAliases.slice(0, 6)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "ws-btn";
        btn.textContent = alias;
        btn.addEventListener("click", () => sendCommand({ cmd: "launch_app", app: alias }));
        els.appButtons.appendChild(btn);
      }
    }
  }

  function applyTelemetry(snap) {
    if (!snap || typeof snap !== "object") return;
    state.telemetry = { ...(state.telemetry || {}), ...snap };
    if (snap.active_workspace != null) state.activeWorkspace = snap.active_workspace;
    if (Array.isArray(snap.cpu_per_core) && snap.cpu_per_core.length) {
      state.coreHistory.push(snap.cpu_per_core.map(Number));
      if (state.coreHistory.length > MAX_CORE_HISTORY) state.coreHistory.shift();
    }
    if (snap.memory_stats) {
      state.services = { ...(state.services || {}), memory: snap.memory_stats };
    }
    if (snap.open_windows_count != null && state.services && state.services.hyprland) {
      state.services.hyprland.windows = snap.open_windows_count;
    }
    renderSegmentedMeters();
    renderInsights();
    renderServices();
    renderControls();
    drawStorageCanvas();
    drawCoresCanvas();
  }

  function clearConfirm() {
    if (confirmTimer) {
      clearInterval(confirmTimer);
      confirmTimer = null;
    }
    state.activeConfirm = null;
    els.confirmCard.classList.add("hidden");
  }

  function showConfirm(id, summary, ttl = 15) {
    clearConfirm();
    state.activeConfirm = id;
    confirmSecondsLeft = ttl;
    els.confirmSummary.textContent = summary;
    els.confirmTimer.textContent = `${ttl}s`;
    els.confirmBar.style.width = "100%";
    els.confirmCard.classList.remove("hidden");
    state.assistantState = "confirm_required";
    renderTopStatus();

    confirmTimer = setInterval(() => {
      confirmSecondsLeft -= 1;
      els.confirmTimer.textContent = `${Math.max(0, confirmSecondsLeft)}s`;
      els.confirmBar.style.width = `${Math.max(0, (confirmSecondsLeft / ttl) * 100)}%`;
      if (confirmSecondsLeft <= 0) {
        clearConfirm();
        state.assistantState = "idle";
        state.lastAssistantText = "Confirmation expired. Action cancelled.";
        renderCaptions();
        renderTopStatus();
      }
    }, 1000);
  }

  function drawCoresCanvas() {
    const canvas = els.coresCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const hasData = state.coreHistory.length > 0;
    els.coresEmpty.classList.toggle("hidden", hasData);

    const originX = 112;
    const originY = 30;
    const dx = 16;
    const dy = 7;
    const cols = hasData ? Math.min(12, state.coreHistory[state.coreHistory.length - 1].length) : 8;
    const rows = hasData ? state.coreHistory.length : 6;

    // Subtle isometric base grid
    ctx.strokeStyle = "rgba(110, 198, 255, 0.16)";
    ctx.lineWidth = 1;
    for (let r = 0; r <= rows; r++) {
      ctx.beginPath();
      ctx.moveTo(originX - r * 7, originY + r * 7 + 50);
      ctx.lineTo(originX - r * 7 + cols * dx, originY + r * 7 + cols * dy * 0.45 + 50);
      ctx.stroke();
    }
    if (!hasData) return;

    const maxBarH = 52;
    for (let r = 0; r < state.coreHistory.length; r++) {
      const sample = state.coreHistory[r];
      const depthAlpha = 0.28 + (r / state.coreHistory.length) * 0.72;
      for (let c = 0; c < cols; c++) {
        const val = Math.max(0, Math.min(100, sample[c] || 0));
        const bh = Math.max(2, (val / 100) * maxBarH);
        const bx = originX - r * 7 + c * dx;
        const by = originY + r * 6 + c * dy * 0.45 + 56;
        const col = val >= 85 ? `rgba(255,42,75,${depthAlpha})` : val >= 65 ? `rgba(247,201,107,${depthAlpha})` : `rgba(82,212,255,${depthAlpha})`;
        ctx.fillStyle = col;
        ctx.fillRect(bx, by - bh, 8, bh);
        ctx.fillStyle = `rgba(235,248,255,${depthAlpha * 0.7})`;
        ctx.fillRect(bx, by - bh, 8, 2);
      }
    }
  }

  function drawStorageCanvas() {
    const canvas = els.storageCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const disks = state.telemetry && Array.isArray(state.telemetry.disks) ? state.telemetry.disks : [];
    els.storageEmpty.classList.toggle("hidden", disks.length > 0);
    if (!disks.length) {
      els.storageTotalFree.textContent = "—";
      ctx.strokeStyle = "rgba(110,198,255,0.18)";
      ctx.beginPath();
      ctx.moveTo(20, 96);
      ctx.lineTo(w - 20, 96);
      ctx.stroke();
      return;
    }

    const totalFree = disks.reduce((acc, d) => acc + Number(d.free_gb || 0), 0);
    els.storageTotalFree.textContent = `${totalFree.toFixed(1)} GB free`;

    const slotW = (w - 32) / Math.max(1, disks.length);
    const colW = Math.min(28, slotW * 0.56);
    const baseY = 92;
    const maxH = 68;

    disks.forEach((d, idx) => {
      const cx = 16 + slotW * idx + slotW / 2;
      const pct = Math.max(0, Math.min(100, Number(d.used_percent || 0)));
      const fillH = Math.max(4, (pct / 100) * maxH);
      const color = pct >= 88 ? "#ff2a4b" : pct >= 75 ? "#f7c96b" : "#3bc9ff";

      // Wireframe outer shell
      ctx.strokeStyle = "rgba(180,225,255,0.45)";
      ctx.lineWidth = 1;
      ctx.strokeRect(cx - colW / 2, baseY - maxH, colW, maxH);

      // Filled inner column
      const grad = ctx.createLinearGradient(0, baseY - fillH, 0, baseY);
      grad.addColorStop(0, color);
      grad.addColorStop(1, "rgba(6, 20, 36, 0.85)");
      ctx.fillStyle = grad;
      ctx.fillRect(cx - colW / 2 + 2, baseY - fillH, colW - 4, fillH);

      // Top cap highlight
      ctx.fillStyle = "rgba(255,255,255,0.6)";
      ctx.fillRect(cx - colW / 2 + 2, baseY - fillH, colW - 4, 2);

      // Label + free GB
      ctx.fillStyle = "#eaf6ff";
      ctx.font = "600 10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(String(d.label || d.mount).slice(0, 7), cx, baseY + 14);
      ctx.fillStyle = "#8ab0c8";
      ctx.font = "400 10px ui-monospace, monospace";
      ctx.fillText(`${Math.round(d.free_gb)}G`, cx, baseY + 26);
    });
  }

  function drawWaveform() {
    const canvas = els.waveCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const mid = h / 2;
    const step = w / WAVE_BARS;
    const pal = palette();

    for (let i = 0; i < WAVE_BARS; i++) {
      const val = state.waveHistory[i];
      const barH = val == null ? 2 : Math.max(2, Math.min(mid - 3, val * 90));
      ctx.fillStyle = val == null ? "rgba(110, 198, 255, 0.25)" : pal.primary;
      ctx.fillRect(i * step + 1, mid - barH, Math.max(1.5, step - 2.4), barH * 2);
    }
  }

  // Cursor-tracking mechanical optical eye (original sci-fi iris design)
  function drawOpticalEye() {
    tick += 0.025;
    const canvas = els.eyeCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    ctx.clearRect(0, 0, w, h);

    // Smooth spring follow toward cursor position
    state.cursor.x += (state.cursor.targetX - state.cursor.x) * 0.14;
    state.cursor.y += (state.cursor.targetY - state.cursor.y) * 0.14;
    const gazeMax = 24;
    const gx = (state.cursor.x - 0.5) * 2 * gazeMax;
    const gy = (state.cursor.y - 0.5) * 2 * gazeMax;

    const pal = palette();
    const minimal = state.opticsMode === "minimal";

    // Ambient optical glow
    const glow = ctx.createRadialGradient(cx, cy, 18, cx, cy, 200);
    glow.addColorStop(0, pal.glow);
    glow.addColorStop(0.55, "rgba(6, 20, 40, 0.12)");
    glow.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(cx, cy, 200, 0, Math.PI * 2);
    ctx.fill();

    // 4 Corner reticle L-brackets
    ctx.strokeStyle = pal.alert ? "rgba(255,140,158,0.8)" : "rgba(180,232,255,0.75)";
    ctx.lineWidth = 1.6;
    const b = 152;
    const bl = 22;
    for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      ctx.beginPath();
      ctx.moveTo(cx + sx * b, cy + sy * (b - bl));
      ctx.lineTo(cx + sx * b, cy + sy * b);
      ctx.lineTo(cx + sx * (b - bl), cy + sy * b);
      ctx.stroke();
    }

    // Outer crosshair hairlines
    ctx.strokeStyle = "rgba(110, 198, 255, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - 196, cy); ctx.lineTo(cx - 128, cy);
    ctx.moveTo(cx + 128, cy); ctx.lineTo(cx + 196, cy);
    ctx.moveTo(cx, cy - 196); ctx.lineTo(cx, cy - 128);
    ctx.moveTo(cx, cy + 128); ctx.lineTo(cx, cy + 196);
    ctx.stroke();

    // Radial RMS equalizer ticks (real RMS only; minimal resting ring when null)
    const ticks = 96;
    for (let i = 0; i < ticks; i++) {
      const a = (i / ticks) * Math.PI * 2;
      const wVal = state.liveRms != null
        ? state.liveRms * 120 * (0.4 + 0.6 * Math.abs(Math.sin(i * 0.45 + tick * 6)))
        : (i % 4 === 0 ? 10 : 4);
      const len = minimal ? (i % 8 === 0 ? 8 : 3) : Math.max(3, Math.min(46, wVal));
      ctx.strokeStyle = i % 12 === 0 ? "#eaf7ff" : pal.ring;
      ctx.globalAlpha = state.liveRms != null ? 0.9 : 0.48;
      ctx.lineWidth = i % 4 === 0 ? 2 : 1.1;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * 124, cy + Math.sin(a) * 124);
      ctx.lineTo(cx + Math.cos(a) * (124 + len), cy + Math.sin(a) * (124 + len));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Counter-rotating gimbal arcs
    if (!minimal) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(tick * 0.28);
      ctx.strokeStyle = pal.primary;
      ctx.lineWidth = 3;
      for (let i = 0; i < 3; i++) {
        const s = i * ((Math.PI * 2) / 3);
        ctx.beginPath();
        ctx.arc(0, 0, 108, s, s + 1.05);
        ctx.stroke();
      }
      ctx.restore();

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-tick * 0.45);
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([14, 22]);
      ctx.beginPath();
      ctx.arc(0, 0, 96, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // Outer optical housing bezel
    ctx.beginPath();
    ctx.arc(cx, cy, 88, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(4, 10, 20, 0.78)";
    ctx.fill();
    ctx.strokeStyle = pal.ring;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Subtle iris socket clip so cursor-tracking eye never escapes the housing
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, 82, 0, Math.PI * 2);
    ctx.clip();

    const ix = cx + gx;
    const iy = cy + gy;

    // Radial optical filament fibers (original camera-aperture texture)
    const irisGrad = ctx.createRadialGradient(ix, iy, 12, ix, iy, 62);
    irisGrad.addColorStop(0, "#02060c");
    irisGrad.addColorStop(0.32, pal.deep);
    irisGrad.addColorStop(0.75, pal.primary);
    irisGrad.addColorStop(1, "rgba(4,12,24,0.92)");
    ctx.beginPath();
    ctx.arc(ix, iy, 62, 0, Math.PI * 2);
    ctx.fillStyle = irisGrad;
    ctx.fill();

    for (let i = 0; i < 64; i++) {
      const a = (i / 64) * Math.PI * 2 + tick * 0.08;
      ctx.strokeStyle = i % 2 === 0 ? "rgba(220,246,255,0.45)" : `${pal.primary}88`;
      ctx.lineWidth = i % 8 === 0 ? 1.5 : 0.8;
      ctx.beginPath();
      ctx.moveTo(ix + Math.cos(a) * 24, iy + Math.sin(a) * 24);
      ctx.lineTo(ix + Math.cos(a) * (54 + (i % 3) * 3), iy + Math.sin(a) * (54 + (i % 3) * 3));
      ctx.stroke();
    }

    // Concentric iris calibration ring
    ctx.strokeStyle = "rgba(235, 248, 255, 0.72)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(ix, iy, 56, 0, Math.PI * 2);
    ctx.stroke();

    // Mechanical pupil (dilates subtly on listening/thinking)
    const pupilR = state.assistantState === "listening" ? 23 : state.assistantState === "thinking" ? 17 : 20;
    ctx.beginPath();
    ctx.arc(ix, iy, pupilR, 0, Math.PI * 2);
    ctx.fillStyle = "#03060b";
    ctx.fill();
    ctx.strokeStyle = pal.primary;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Inner lens core dot
    ctx.beginPath();
    ctx.arc(ix + gx * 0.12, iy + gy * 0.12, 4, 0, Math.PI * 2);
    ctx.fillStyle = "#eef9ff";
    ctx.fill();

    // Specular lens catchlights
    ctx.beginPath();
    ctx.arc(ix - 17, iy - 16, 7.5, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.78)";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(ix + 14, iy + 18, 3, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.42)";
    ctx.fill();

    ctx.restore();

    drawWaveform();
    requestAnimationFrame(drawOpticalEye);
  }

  function sendCommand(payload) {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      console.warn("JARVIS WebSocket offline when sending command:", payload);
      state.lastAssistantText = "Daemon offline — trying to reconnect...";
      renderCaptions();
      connectDaemon();
      return;
    }
    reqCounter += 1;
    ws.send(JSON.stringify({ ...payload, request_id: `hud_${reqCounter}` }));
  }

  function handleEvent(evt) {
    const type = evt.type;
    const p = evt.payload || {};

    if (type === "hello") {
      state.connected = true;
      state.assistantState = evt.state || "idle";
      state.micMuted = Boolean(p.mic_muted);
      state.audioRunning = Boolean(p.audio_running);
      state.model = p.model || null;
      state.fastModel = p.fast_model || null;
      state.appAliases = Array.isArray(p.app_aliases) ? p.app_aliases : [];
      state.services = p.services || null;
      if (p.snapshot) applyTelemetry(p.snapshot);
      if (p.pending_confirmation) {
        showConfirm(p.pending_confirmation.id, p.pending_confirmation.summary);
      }
      renderTopStatus();
      renderServices();
      renderControls();
      // Probe OmniRoute immediately on connect so Services shows real reachability.
      sendCommand({ cmd: "health" });
      return;
    }

    if (type === "telemetry") {
      applyTelemetry(p);
      return;
    }

    if (type === "services") {
      state.services = { ...(state.services || {}), ...p };
      renderTopStatus();
      renderServices();
      return;
    }

    if (type === "state_change") {
      state.assistantState = evt.state || "idle";
      if (p.text) state.lastAssistantText = String(p.text);
      renderTopStatus();
      renderCaptions();
      return;
    }

    if (type === "mic_muted") {
      state.micMuted = Boolean(p.mic_muted);
      if (state.services && state.services.audio) state.services.audio.muted = state.micMuted;
      renderTopStatus();
      renderServices();
      return;
    }

    if (type === "audio_level" && typeof p.rms === "number") {
      state.liveRms = p.rms;
      state.waveHistory.push(p.rms);
      if (state.waveHistory.length > WAVE_BARS) state.waveHistory.shift();
      return;
    }

    if (type === "transcript_cleaned") {
      state.lastUserText = String(p.cleaned || p.raw || "");
      state.assistantState = evt.state || "thinking";
      renderCaptions();
      renderTopStatus();
      return;
    }

    if (type === "thinking") {
      if (p.model) state.fastModel = String(p.model);
      state.assistantState = "thinking";
      renderTopStatus();
      return;
    }

    if (type === "tool_start") {
      state.assistantState = "executing";
      renderTopStatus();
      return;
    }

    if (type === "confirm_required") {
      showConfirm(p.confirmation_id, p.summary);
      return;
    }

    if (type === "reply") {
      state.lastAssistantText = p.text ? String(p.text) : null;
      state.assistantState = "idle";
      renderCaptions();
      renderTopStatus();
      return;
    }

    if (type === "error") {
      state.assistantState = "error";
      state.lastAssistantText = String(p.error || "Unknown daemon error");
      renderCaptions();
      renderTopStatus();
      return;
    }

    if (type === "command_result" && !evt.ok && evt.error) {
      state.lastAssistantText = String(evt.error);
      renderCaptions();
    }
  }

  async function connectDaemon() {
    const cfg = await resolveDaemonConfig();
    state.wsPort = cfg.port;
    if (!cfg.token) {
      state.connected = false;
      renderTopStatus();
      scheduleReconnect();
      return;
    }
    const url = `ws://${cfg.host}:${cfg.port}/?token=${encodeURIComponent(cfg.token)}`;
    ws = new WebSocket(url);
    ws.onopen = () => {
      reconnectAttempt = 0;
      state.connected = true;
      renderTopStatus();
    };
    ws.onmessage = (ev) => {
      try {
        handleEvent(JSON.parse(ev.data));
      } catch {
        // Ignore malformed messages safely.
      }
    };
    ws.onclose = () => {
      ws = null;
      state.connected = false;
      renderTopStatus();
      scheduleReconnect();
    };
    ws.onerror = () => {
      state.connected = false;
      renderTopStatus();
    };
  }

  function scheduleReconnect() {
    const delay = Math.min(8000, 1000 * Math.pow(2, reconnectAttempt));
    reconnectAttempt += 1;
    setTimeout(connectDaemon, delay);
  }

  function togglePanel(key) {
    state.panels[key] = !state.panels[key];
    document.querySelectorAll(`[data-panel="${key}"]`).forEach((el) => {
      el.classList.toggle("hidden", !state.panels[key]);
    });
    const dockBtn = document.querySelector(`[data-action="${key}"]`);
    if (dockBtn) dockBtn.classList.toggle("active", state.panels[key]);
  }

  async function hideOverlay() {
    if (hasTauri()) {
      await window.__TAURI__.core.invoke("hide_window");
    }
  }

  // Track cursor across the entire viewport so the eye follows seamlessly
  window.addEventListener("mousemove", (e) => {
    state.cursor.targetX = e.clientX / Math.max(1, window.innerWidth);
    state.cursor.targetY = e.clientY / Math.max(1, window.innerHeight);
    state.cursor.active = true;
  });
  window.addEventListener("mouseleave", () => {
    state.cursor.targetX = 0.5;
    state.cursor.targetY = 0.5;
  });

  // Button listeners
  els.micPill.addEventListener("click", () => sendCommand({ cmd: "mute", value: "toggle" }));
  els.corePill.addEventListener("click", () => sendCommand({ cmd: "health" }));
  els.voiceOrbBtn.addEventListener("click", () => sendCommand({ cmd: "toggle" }));
  els.btnConfirm.addEventListener("click", () => {
    const cid = state.activeConfirm;
    clearConfirm();
    sendCommand({ cmd: "confirm", id: cid });
  });
  els.btnCancel.addEventListener("click", () => {
    const cid = state.activeConfirm;
    clearConfirm();
    sendCommand({ cmd: "cancel", id: cid });
  });

  document.querySelectorAll("[data-hide-panel]").forEach((btn) => {
    btn.addEventListener("click", () => togglePanel(btn.dataset.hidePanel));
  });

  document.querySelectorAll(".dock-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.action;
      if (action === "talk") return sendCommand({ cmd: "toggle" });
      if (action === "type") {
        els.controlsDrawer.classList.add("hidden");
        els.typeDrawer.classList.toggle("hidden");
        if (!els.typeDrawer.classList.contains("hidden")) els.cmdInput.focus();
        return;
      }
      if (action === "controls") {
        els.typeDrawer.classList.add("hidden");
        els.controlsDrawer.classList.toggle("hidden");
        return;
      }
      if (action === "optics") {
        const idx = (OPTICS_MODES.indexOf(state.opticsMode) + 1) % OPTICS_MODES.length;
        state.opticsMode = OPTICS_MODES[idx];
        els.opticsLabel.textContent = state.opticsMode === "auto" ? "Optics" : state.opticsMode;
        renderTopStatus();
        return;
      }
      if (action === "close") return hideOverlay();
      if (["today", "system", "storage", "services"].includes(action)) togglePanel(action);
    });
  });

  els.typeDrawer.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = els.cmdInput.value.trim();
    if (!text) return;
    state.lastUserText = text;
    els.cmdInput.value = "";
    renderCaptions();
    sendCommand({ cmd: "ask", text });
  });
  els.closeTypeBtn.addEventListener("click", () => els.typeDrawer.classList.add("hidden"));
  els.closeControlsBtn.addEventListener("click", () => els.controlsDrawer.classList.add("hidden"));

  els.ctrlVol.addEventListener("change", () => {
    sendCommand({ cmd: "set_volume", percent: Number(els.ctrlVol.value) });
  });
  els.ctrlBri.addEventListener("change", () => {
    sendCommand({ cmd: "set_brightness", percent: Number(els.ctrlBri.value) });
  });
  els.ctrlDim.addEventListener("input", () => {
    const pct = Number(els.ctrlDim.value);
    els.ctrlDimVal.textContent = `${pct}%`;
    document.documentElement.style.setProperty("--overlay-dim", String(pct / 100));
  });
  els.ctrlHealthBtn.addEventListener("click", () => sendCommand({ cmd: "health" }));
  els.ctrlNewConvBtn.addEventListener("click", () => sendCommand({ cmd: "new_conversation", title: "HUD Session" }));

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (state.activeConfirm) {
        const cid = state.activeConfirm;
        clearConfirm();
        sendCommand({ cmd: "cancel", id: cid });
      } else if (!els.typeDrawer.classList.contains("hidden")) {
        els.typeDrawer.classList.add("hidden");
      } else if (!els.controlsDrawer.classList.contains("hidden")) {
        els.controlsDrawer.classList.add("hidden");
      } else {
        hideOverlay();
      }
    }
  });

  // Boot cleanly with ALL data null until jarvisd delivers real telemetry & analysis.
  updateClock();
  setInterval(updateClock, 1000);
  renderTopStatus();
  renderSegmentedMeters();
  renderInsights();
  renderServices();
  renderControls();
  drawCoresCanvas();
  drawStorageCanvas();
  drawOpticalEye();
  connectDaemon();
})();
