/* KVMem Skydive Mode Console View. Safe DOM rendering only; no innerHTML. */
"use strict";
(() => {
  const view = document.querySelector('[data-view="skydive"]');
  const root = view?.querySelector('[data-skydive-root]');
  if (!view || !root) {
    document.documentElement.dataset.skydiveReady = "true";
    return;
  }

  const tr = (zh, en) => (window.monitorI18n?.language === "en" ? en : zh);
  const make = (tag, attrs = {}, text) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === false || v === null || v === undefined) continue;
      el.setAttribute(k, v === true ? "" : String(v));
    }
    if (text !== undefined) el.textContent = text;
    return el;
  };

  let token = "";
  let state = null;
  let busyAction = "";
  let consentBusy = false;
  let notice = null; // { tone: 'ok'|'error'|'warn'|'info', text: string }
  let pollTimer = null;
  let activeFetch = null;
  let built = false;

  const ui = {};

  function formatMiB(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 MiB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MiB";
  }

  function formatSpeed(bps) {
    if (!Number.isFinite(bps) || bps <= 0) return "";
    if (bps >= 1024 * 1024) return (bps / (1024 * 1024)).toFixed(1) + " MiB/s";
    return Math.round(bps / 1024) + " KiB/s";
  }

  function formatTime(ms) {
    if (!ms) return "—";
    try {
      return new Date(ms).toLocaleString(window.monitorI18n?.language || "zh-CN", {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    } catch {
      return String(ms);
    }
  }

  function setNotice(tone, text) {
    notice = text ? { tone, text } : null;
    renderNotice();
  }

  function renderNotice() {
    if (!ui.alert) return;
    if (!notice || !notice.text) {
      ui.alert.hidden = true;
      ui.alert.textContent = "";
      return;
    }
    ui.alert.hidden = false;
    ui.alert.dataset.tone = notice.tone;
    ui.alert.textContent = notice.text;
  }

  async function ensureToken() {
    if (token) return token;
    const resp = await fetch("/api/launcher/info", { cache: "no-store" });
    if (!resp.ok) throw new Error(tr("无法读取控制台令牌", "Failed to read console token"));
    const data = await resp.json();
    if (typeof data?.token !== "string" || !data.token) {
      throw new Error(tr("控制台令牌无效", "Invalid console token"));
    }
    token = data.token;
    return token;
  }

  async function postSkydive(endpoint, payload = {}) {
    const authToken = await ensureToken();
    const resp = await fetch(`/api/skydive/${endpoint}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-KVMem-Token": authToken,
      },
      body: JSON.stringify(payload),
      cache: "no-store",
    });
    let data = {};
    try {
      data = await resp.json();
    } catch {
      data = {};
    }
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function setBadge(el, kind, text) {
    if (!el) return;
    if (kind) el.dataset.kind = kind;
    else delete el.dataset.kind;
    el.textContent = text;
  }

  function buildLayout() {
    root.replaceChildren();

    // Hero
    const hero = make("header", { class: "s-skydive-hero" });
    const heroText = make("div", { class: "s-skydive-hero-text" });
    const titleRow = make("div", { class: "s-skydive-title-row" });
    ui.title = make("h1", {});
    ui.heroBadge = make("span", { class: "s-badge", "data-skydive-overall": "" });
    titleRow.append(ui.title, ui.heroBadge);
    ui.subtitle = make("p", { class: "s-skydive-subtitle" });
    heroText.append(titleRow, ui.subtitle);

    const heroActions = make("div", { class: "s-skydive-hero-actions" });
    ui.gotoConfigBtn = make("button", { type: "button", class: "s-button", "data-skydive-goto-config": "" });
    ui.gotoConfigBtn.onclick = () => document.querySelector('[data-page="config"]')?.click();
    ui.refreshBtn = make("button", { type: "button", class: "s-button", "data-skydive-refresh": "" });
    ui.refreshBtn.onclick = () => fetchStatus(true);
    heroActions.append(ui.gotoConfigBtn, ui.refreshBtn);
    hero.append(heroText, heroActions);

    ui.alert = make("div", { class: "s-skydive-alert", role: "status", "aria-live": "polite", hidden: true });

    // Main 2-column grid
    const grid = make("div", { class: "s-skydive-grid" });
    const leftCol = make("div", { class: "s-skydive-col" });
    const rightCol = make("div", { class: "s-skydive-col" });

    // ---- Card 1: Live Readiness Checklist ----
    const checkCard = make("section", { class: "s-card s-skydive-card", "data-skydive-checklist": "" });
    const checkHead = make("div", { class: "s-card-head" });
    const checkHeadCopy = make("div", {});
    ui.checkTitle = make("h2", { class: "s-title" });
    ui.checkSub = make("p", { class: "s-skydive-card-sub" });
    checkHeadCopy.append(ui.checkTitle, ui.checkSub);
    checkHead.append(checkHeadCopy);

    const checksList = make("div", { class: "s-skydive-checks" });

    function makeCheckRow(key) {
      const row = make("div", { class: "s-skydive-check", "data-skydive-check": key });
      const top = make("div", { class: "s-skydive-check-top" });
      const name = make("span", { class: "s-skydive-check-name" });
      const badge = make("span", { class: "s-badge" });
      top.append(name, badge);
      const detail = make("p", { class: "s-skydive-check-detail" });
      const chips = make("div", { class: "s-skydive-chips", hidden: true });
      row.append(top, detail, chips);
      checksList.append(row);
      return { row, name, badge, detail, chips };
    }

    ui.chkKvmem = makeCheckRow("kvmem");
    ui.chkVision = makeCheckRow("vision");
    ui.chkBinary = makeCheckRow("binary");
    ui.chkRuntime = makeCheckRow("runtime");
    ui.chkAsr = makeCheckRow("asr");

    // Voice runtime repair button inside chkRuntime (shown only when missing)
    const runtimeActions = make("div", { class: "s-skydive-check-actions", hidden: true });
    ui.repairRuntimeBtn = make("button", {
      type: "button",
      class: "s-button s-skydive-btn-primary",
      "data-skydive-repair-runtime": "",
    });
    ui.repairRuntimeBtn.onclick = () => handleInstallVoice("runtime");
    runtimeActions.append(ui.repairRuntimeBtn);
    ui.runtimeActions = runtimeActions;
    ui.chkRuntime.row.append(runtimeActions);

    // Voice model download controls & live progress bar inside chkAsr
    const asrActions = make("div", { class: "s-skydive-check-actions" });
    ui.installVoiceBtn = make("button", {
      type: "button",
      class: "s-button s-skydive-btn-primary",
      "data-skydive-install-voice": "",
    });
    ui.installVoiceBtn.onclick = () => handleInstallVoice("all");
    asrActions.append(ui.installVoiceBtn);

    ui.dlProgressWrap = make("div", { class: "s-skydive-progress", "data-skydive-dl-progress": "", hidden: true });
    const dlRow = make("div", { class: "s-skydive-progress-row" });
    ui.dlLabel = make("span", {});
    ui.dlBytes = make("span", {});
    dlRow.append(ui.dlLabel, ui.dlBytes);
    const dlTrack = make("div", { class: "s-track", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100" });
    ui.dlBar = make("div", { class: "s-bar s-bar-info", style: "width:0%" });
    dlTrack.append(ui.dlBar);
    ui.dlTrack = dlTrack;
    ui.dlError = make("p", { class: "s-skydive-progress-error", hidden: true });
    ui.dlProgressWrap.append(dlRow, dlTrack, ui.dlError);
    ui.chkAsr.row.append(asrActions, ui.dlProgressWrap);

    checkCard.append(checkHead, checksList);

    // ---- Card 3 (Left bottom): Launch Controls & Live Runtime Logs ----
    const runCard = make("section", { class: "s-card s-skydive-card", "data-skydive-runtime": "" });
    const runHead = make("div", { class: "s-card-head" });
    const runHeadCopy = make("div", {});
    ui.runTitle = make("h2", { class: "s-title" });
    ui.runSub = make("p", { class: "s-skydive-card-sub" });
    runHeadCopy.append(ui.runTitle, ui.runSub);
    ui.runBadge = make("span", { class: "s-badge", "data-skydive-proc-badge": "" });
    runHead.append(runHeadCopy, ui.runBadge);

    const controls = make("div", { class: "s-skydive-controls" });
    ui.startMicBtn = make("button", {
      type: "button",
      class: "s-button s-skydive-btn-primary",
      "data-skydive-start": "mic",
    });
    ui.startMicBtn.onclick = () => handleStart("mic");
    ui.startChatBtn = make("button", {
      type: "button",
      class: "s-button",
      "data-skydive-start": "chat",
    });
    ui.startChatBtn.onclick = () => handleStart("chat");
    ui.stopBtn = make("button", {
      type: "button",
      class: "s-button s-skydive-btn-danger",
      "data-skydive-stop": "",
      disabled: true,
    });
    ui.stopBtn.onclick = handleStop;
    controls.append(ui.startMicBtn, ui.startChatBtn, ui.stopBtn);

    ui.prereqHint = make("div", { class: "s-skydive-alert", "data-tone": "warn", hidden: true });

    const meta = make("dl", { class: "s-skydive-meta" });
    function makeMeta(key) {
      const wrap = make("div", {});
      const dt = make("dt", {});
      const dd = make("dd", { "data-skydive-meta": key }, "—");
      wrap.append(dt, dd);
      meta.append(wrap);
      return { dt, dd };
    }
    ui.metaState = makeMeta("state");
    ui.metaMode = makeMeta("mode");
    ui.metaPid = makeMeta("pid");
    ui.metaStarted = makeMeta("started");
    ui.metaExit = makeMeta("exit");

    const logHead = make("div", { class: "s-skydive-log-head" });
    ui.logLabel = make("span", {});
    ui.logCount = make("span", {});
    logHead.append(ui.logLabel, ui.logCount);
    ui.logsPre = make("pre", { class: "s-skydive-logs", "data-skydive-logs": "" });

    runCard.append(runHead, controls, ui.prereqHint, meta, logHead, ui.logsPre);

    // ---- Card 2 (Right top): Safety Consent & Hotkeys ----
    const safetyCard = make("section", { class: "s-card s-skydive-card", "data-skydive-safety": "" });
    const safetyHead = make("div", { class: "s-card-head" });
    const safetyHeadCopy = make("div", {});
    ui.safetyTitle = make("h2", { class: "s-title" });
    ui.safetySub = make("p", { class: "s-skydive-card-sub" });
    safetyHeadCopy.append(ui.safetyTitle, ui.safetySub);
    ui.consentBadge = make("span", { class: "s-badge", "data-skydive-consent-badge": "" });
    safetyHead.append(safetyHeadCopy, ui.consentBadge);

    const toggles = make("div", { class: "s-skydive-toggles" });
    function makeToggle(key) {
      const label = make("label", { class: "s-skydive-toggle" });
      const input = make("input", { type: "checkbox", "data-skydive-consent": key });
      const copy = make("span", { class: "s-skydive-toggle-copy" });
      const title = make("strong", {});
      const desc = make("small", {});
      copy.append(title, desc);
      label.append(input, copy);
      toggles.append(label);
      input.addEventListener("change", () => handleConsentChange(key, input.checked));
      return { label, input, title, desc };
    }
    ui.togApps = makeToggle("allowDesktopApps");
    ui.togInput = makeToggle("allowSystemInput");
    ui.togGate = makeToggle("confirmGate");
    ui.togAppendOnly = makeToggle("appendOnlyHistory");

    ui.settingsPathEl = make("p", { class: "s-skydive-path", "data-skydive-settings-path": "" });

    ui.hotkeysTitle = make("h3", { class: "s-title", style: "font-size:14px;margin-top:4px" });
    const hotkeys = make("div", { class: "s-skydive-hotkeys" });
    ui.hotkeyEls = [];
    for (const keyText of ["Alt+Space", "Alt+Shift+S", "Alt+Shift+M", "Mouse"]) {
      const box = make("div", { class: "s-skydive-hotkey" });
      const kbd = make("kbd", {}, keyText);
      const span = make("span", {});
      box.append(kbd, span);
      hotkeys.append(box);
      ui.hotkeyEls.push({ kbd, span, keyText });
    }

    safetyCard.append(safetyHead, toggles, ui.settingsPathEl, ui.hotkeysTitle, hotkeys);

    // ---- Card 4 (Right bottom): System Requirements & Disclaimer ----
    const reqCard = make("section", { class: "s-card s-skydive-card", "data-skydive-requirements": "" });
    ui.reqTitle = make("h2", { class: "s-title" });
    ui.reqList = make("ul", { class: "s-skydive-req-list" });
    ui.disclaimer = make("p", { class: "s-skydive-disclaimer" });
    reqCard.append(ui.reqTitle, ui.reqList, ui.disclaimer);

    leftCol.append(checkCard, runCard);
    rightCol.append(safetyCard, reqCard);
    grid.append(leftCol, rightCol);

    root.append(hero, ui.alert, grid);
    built = true;
    applyStaticCopy();
  }

  function applyStaticCopy() {
    if (!built) return;
    ui.title.textContent = tr("Skydive 模式 · 本地语音桌面助手", "Skydive Mode · Local Voice Desktop Agent");
    ui.subtitle.textContent = tr(
      "提供类似 Skydive 的本地免费语音桌面操控体验，结合 PolyStrata 全双工协同协议：语音打断急停、SpeechStart 零解码屏幕预填、本地 CPU 语音识别与安全桌面操作。",
      "Skydive-style local free voice desktop control powered by PolyStrata full-duplex co-design: millisecond barge-in interrupt, SpeechStart zero-decode screen prefill, CPU-only local ASR, and guarded desktop actions."
    );
    ui.gotoConfigBtn.textContent = tr("前往启动配置 →", "Launch config →");
    ui.refreshBtn.textContent = tr("刷新状态", "Refresh");

    ui.checkTitle.textContent = tr("运行就绪检查", "Live Readiness Checklist");
    ui.checkSub.textContent = tr(
      "自动检测本地 KVMem 服务、视觉编码器、Skydive 桌面代理程序与本地语音组件。",
      "Live status of the local KVMem endpoint, vision encoder, Skydive desktop agent, and voice assets."
    );
    ui.chkKvmem.name.textContent = tr("1. KVMem 服务与全双工协同协议", "1. KVMem Service & Full-Duplex Protocol");
    ui.chkVision.name.textContent = tr("2. 视觉编码器（屏幕理解）", "2. Vision Encoder (Screen Grounding)");
    ui.chkBinary.name.textContent = tr("3. Skydive 桌面代理程序", "3. Skydive Desktop Agent");
    ui.chkRuntime.name.textContent = tr("4. 本地语音底座（sherpa-onnx + Silero VAD）", "4. Voice Runtime (sherpa-onnx + Silero VAD)");
    ui.chkAsr.name.textContent = tr("5. SenseVoice-Small INT8 语音识别模型", "5. SenseVoice-Small INT8 ASR Model");

    ui.runTitle.textContent = tr("启动与实时日志", "Launch & Live Runtime");
    ui.runSub.textContent = tr(
      "支持语音模式（--mic）与文字浮窗模式（--chat），停止时同步向 KVMem 发送急停信号。",
      "Launch Voice Mode (--mic) or Text HUD Mode (--chat); Stop also sends /v1/kv/interrupt to KVMem."
    );
    ui.metaState.dt.textContent = tr("状态", "State");
    ui.metaMode.dt.textContent = tr("模式", "Mode");
    ui.metaPid.dt.textContent = "PID";
    ui.metaStarted.dt.textContent = tr("启动时间", "Started");
    ui.metaExit.dt.textContent = tr("退出码", "Exit code");
    ui.logLabel.textContent = tr("最近运行日志（skydive.log）", "Recent output (skydive.log)");

    ui.safetyTitle.textContent = tr("安全授权与快捷键", "Safety Consent & Hotkeys");
    ui.safetySub.textContent = tr(
      "桌面自动化权限默认关闭；勾选后写入本包 data/KV-Dive.settings.json。",
      "Desktop automation stays off by default; toggles persist to data/KV-Dive.settings.json."
    );
    ui.togApps.title.textContent = tr("允许启动与切换桌面应用（allowDesktopApps）", "Allow launching desktop apps (allowDesktopApps)");
    ui.togApps.desc.textContent = tr(
      "允许 Skydive 桌面代理打开本机应用程序及操作窗口焦点。",
      "Allows the Skydive desktop agent to launch local desktop applications and manage window focus."
    );
    ui.togInput.title.textContent = tr("允许模拟键盘与鼠标输入（allowSystemInput）", "Allow simulated keyboard & mouse input (allowSystemInput)");
    ui.togInput.desc.textContent = tr(
      "允许 Skydive 桌面代理执行点击、输入文本、快捷键与滚轮等交互动作。",
      "Allows the Skydive desktop agent to send clicks, keystrokes, hotkeys, and scroll events."
    );
    ui.togGate.title.textContent = tr("高危操作确认门（DIVE_CONFIRM_GATE=1，默认开启）", "Destructive action confirmation gate (DIVE_CONFIRM_GATE=1, default on)");
    ui.togGate.desc.textContent = tr(
      "删除、覆盖、发送或高风险操作前弹出物理指针确认门，强烈建议保持开启。",
      "Requires explicit physical pointer confirmation before destructive or high-risk actions."
    );
    ui.togAppendOnly.title.textContent = tr(
      "KV 缓存严格只追加历史（兼容旧版 / 自定义构建）",
      "Strict append-only history for KV cache (legacy / custom builds)"
    );
    ui.togAppendOnly.desc.textContent = tr(
      "传递 DIVE_APPEND_ONLY_HISTORY=1 避免原地改写旧消息与旧截图；v0.2.0 起已由 Co-Design v2 按 max_context / 稀疏换页自动扩展历史窗口（该参数对 v0.2.0 无副作用）。修改后重启 Skydive 生效。",
      "Sets DIVE_APPEND_ONLY_HISTORY=1 to preserve KV prefix continuity on custom/legacy builds; v0.2.0 automatically scales history windows via Co-Design v2 (max_context / sparse paging) and safely ignores this flag. Restart Skydive to apply."
    );
    ui.hotkeysTitle.textContent = tr("全局热键与接管控制", "Global Hotkeys & Takeover");

    const hotkeyLabels = [
      [tr("Alt+Space", "Alt+Space"), tr("居中 Spotlight 指令栏", "Centered Spotlight bar")],
      [tr("Alt+Shift+S", "Alt+Shift+S"), tr("紧急停止（<1 ms 中断）", "Emergency stop (<1 ms)")],
      [tr("Alt+Shift+M", "Alt+Shift+M"), tr("麦克风静音 / 取消静音", "Mute / unmute mic")],
      [tr("鼠标点击/滚轮", "Mouse / Wheel"), tr("手动操作立即暂停任务", "Auto-pauses active turn")],
    ];
    ui.hotkeyEls.forEach((item, idx) => {
      item.kbd.textContent = hotkeyLabels[idx][0];
      item.span.textContent = hotkeyLabels[idx][1];
    });

    ui.reqTitle.textContent = tr("系统要求与安全提示", "System Requirements & Notices");
    ui.reqList.replaceChildren();
    const reqItems = [
      [
        tr("无需 dsh：", "No dsh required: "),
        tr(
          "直接调用 Windows 原生 Win32 / COM / UI Automation 与 SendInput，全链路本地运行。",
          "Uses native Windows Win32 / COM / UI Automation and SendInput completely locally."
        ),
      ],
      [
        tr("运行环境：", "Supported OS: "),
        tr(
          "Windows 10 / 11 x64 已解锁交互桌面会话（Edge WebView2 自动启用毛玻璃浮窗，缺失时回退 GDI）。",
          "Unlocked Windows 10 / 11 x64 desktop session (Edge WebView2 frosted-glass HUD with automatic GDI fallback)."
        ),
      ],
      [
        tr("模型要求：", "Local models: "),
        tr(
          "需自备本地多模态 GGUF 模型与配套 mmproj。推荐在「启动配置」选用 PolyStrata · Skydive 语音桌面模板（启用全双工 Co-Design）；llama.cpp 后端以标准 OpenAI 兼容模式运行。",
          "Supply your own multimodal GGUF model + matching mmproj. Use the PolyStrata · Skydive Voice Desktop preset for full-duplex co-design; llama.cpp works in standard OpenAI fallback mode."
        ),
      ],
      [
        tr("语音输入：", "Voice input: "),
        tr(
          "语音模式（--mic）需要本机麦克风，以及按需下载 SenseVoice-Small INT8（约 156 MB 下载 / 228 MB 解压，纯 CPU 运行、不占显存）。文字模式（--chat）无需麦克风与语音模型。",
          "Voice mode (--mic) requires a microphone and on-demand SenseVoice-Small INT8 download (~156 MB download / ~228 MB unpacked, CPU-only, 0 VRAM). Text HUD mode (--chat) works without a mic."
        ),
      ],
      [
        tr("开源致谢：", "Open-source credits: "),
        tr(
          "早期探索与本地安全桌面操控理念（物理接管、本地确认门、HUD 避让）受开源项目 DeskDive（github.com/lymvista/DeskDive）启发，后续为与 KVMem 全双工本地推理深度协同已采用独立架构重新实现；语音链路基于 sherpa-onnx、ONNX Runtime、Silero VAD 与 SenseVoice-Small。",
          "Early exploration and local desktop safety concepts (physical takeover, confirmation gate, HUD avoidance) were inspired by DeskDive (github.com/lymvista/DeskDive) and later re-implemented independently for deep KVMem full-duplex local inference synergy; voice processing uses sherpa-onnx, ONNX Runtime, Silero VAD, and SenseVoice-Small."
        ),
      ],
    ];
    for (const [lead, body] of reqItems) {
      const li = make("li", {});
      li.append(make("strong", {}, lead), document.createTextNode(body));
      ui.reqList.append(li);
    }
    ui.disclaimer.textContent = tr(
      "安全免责提示：开启桌面授权后，模型指令将直接驱动当前 Windows 桌面上的应用程序与键鼠输入。请保持高危确认门开启，勿在无人看管或涉及敏感凭据的桌面场景下自动放行；随时可按 Alt+Shift+S 或点击「停止 Skydive」立即中断。",
      "Safety notice: Once desktop consent is enabled, model actions drive apps and input on your active Windows desktop. Keep the confirmation gate enabled, avoid unattended runs over sensitive sessions, and use Alt+Shift+S or Stop Skydive anytime to halt immediately."
    );

    renderState();
  }

  function renderState() {
    if (!built) return;
    if (!state) {
      setBadge(ui.heroBadge, "", tr("正在读取", "Loading"));
      setBadge(ui.runBadge, "", tr("读取中", "Loading"));
      ui.logsPre.textContent = tr("正在连接控制台接口…", "Connecting to console API…");
      return;
    }

    const { binary, voice_runtime: vrt, asr, voice_download: vdl, settings, process: proc, kvmem } = state;

    // Overall hero badge
    if (proc.running) {
      setBadge(
        ui.heroBadge,
        "generating",
        proc.mode === "mic" ? tr("语音模式运行中", "Voice mode running") : tr("文字浮窗运行中", "Text HUD running")
      );
    } else if (kvmem.health_ok && binary.found && settings.consent_ready) {
      setBadge(ui.heroBadge, "reading", tr("就绪可启动", "Ready to launch"));
    } else {
      setBadge(ui.heroBadge, "queued", tr("待完成前置项", "Setup needed"));
    }

    // 1. KVMem & Duplex check
    ui.chkKvmem.chips.replaceChildren();
    if (kvmem.health_ok && kvmem.duplex_active) {
      const protoVer = kvmem.codesign_version || 1;
      setBadge(ui.chkKvmem.badge, "generating", tr(`已就绪 · 全双工 v${protoVer}`, `Ready · Duplex v${protoVer}`));
      const modelLabel = kvmem.model ? ` · ${kvmem.model}` : "";
      const backendLabel = kvmem.backend || "PolyStrata";
      const ctxSuffix =
        kvmem.max_context && kvmem.kvmem_budget
          ? tr(
              `（上下文 ${kvmem.max_context} / 预算 ${kvmem.kvmem_budget}${kvmem.kvmem_sparse_paging ? " · 稀疏换页已激活" : ""}）`,
              ` (ctx ${kvmem.max_context} / budget ${kvmem.kvmem_budget}${kvmem.kvmem_sparse_paging ? " · sparse paging active" : ""})`
            )
          : "";
      ui.chkKvmem.detail.textContent = tr(
        `端点 ${kvmem.url}（${backendLabel}${modelLabel}）已启用 PolyStrata 全双工协同协议 v${protoVer}${ctxSuffix}。`,
        `Endpoint ${kvmem.url} (${backendLabel}${modelLabel}) has PolyStrata full-duplex co-design v${protoVer} active${ctxSuffix}.`
      );
      if (Array.isArray(kvmem.duplex_features) && kvmem.duplex_features.length) {
        for (const feat of kvmem.duplex_features) {
          ui.chkKvmem.chips.append(make("span", { class: "s-skydive-chip", "data-tone": "ok" }, feat));
        }
        ui.chkKvmem.chips.hidden = false;
      } else {
        ui.chkKvmem.chips.hidden = true;
      }
    } else if (kvmem.health_ok) {
      setBadge(ui.chkKvmem.badge, "reading", tr("已就绪 · 标准兼容模式", "Ready · Stock Fallback"));
      const backendLabel = kvmem.backend || tr("OpenAI 兼容服务", "OpenAI-compatible server");
      ui.chkKvmem.detail.textContent = tr(
        `端点 ${kvmem.url}（${backendLabel}）在线，未检测到 PolyStrata 全双工扩展；Skydive 模式将以标准 OpenAI 兼容模式正常运行。`,
        `Endpoint ${kvmem.url} (${backendLabel}) is online without PolyStrata duplex extensions; Skydive Mode will run cleanly in stock OpenAI-compatible fallback mode.`
      );
      ui.chkKvmem.chips.hidden = true;
    } else {
      setBadge(ui.chkKvmem.badge, "error", tr("未运行", "Not running"));
      ui.chkKvmem.detail.textContent = tr(
        `未检测到运行中的本地 KVMem 服务（探测地址 ${kvmem.url}）。请先在「启动配置」中启动服务。`,
        `No active local KVMem service detected at ${kvmem.url}. Start the inference service in Launch configuration first.`
      );
      ui.chkKvmem.chips.hidden = true;
    }

    // 2. Vision encoder check
    ui.chkVision.chips.hidden = true;
    if (kvmem.vision_images === true) {
      setBadge(ui.chkVision.badge, "generating", tr("已启用", "Enabled"));
      ui.chkVision.detail.textContent = tr(
        "当前 KVMem 服务已开启视觉编码（/health images=true），支持屏幕视觉定位与多模态理解。",
        "KVMem reports vision enabled (/health images=true); screenshot grounding and multimodal perception are active."
      );
    } else if (kvmem.vision_images === false) {
      setBadge(ui.chkVision.badge, "queued", tr("未启用", "Disabled"));
      ui.chkVision.detail.textContent = tr(
        "当前服务未加载视觉编码器（images=false）。桌面截屏理解需要多模态模型及 mmproj；建议使用 PolyStrata · Skydive 语音桌面模板重启服务。",
        "Vision encoder is not loaded (images=false). Screen grounding needs a multimodal model + mmproj; restart with the PolyStrata · Skydive Voice Desktop preset."
      );
    } else {
      setBadge(ui.chkVision.badge, "", tr("待检测", "Pending"));
      ui.chkVision.detail.textContent = tr(
        "启动本地 KVMem 服务后将自动探测视觉编码器状态。",
        "Vision encoder status will be probed automatically once KVMem is running."
      );
    }

    // 3. Skydive desktop agent binary check
    ui.chkBinary.chips.hidden = true;
    if (binary.found) {
      const verText = binary.version ? `v${binary.version}` : tr("已安装", "Installed");
      setBadge(ui.chkBinary.badge, "generating", tr(`已就绪 · ${verText}`, `Ready · ${verText}`));
      ui.chkBinary.detail.textContent = `${verText} · ${binary.path}`;
    } else {
      setBadge(ui.chkBinary.badge, "error", tr("未找到", "Missing"));
      ui.chkBinary.detail.textContent = tr(
        `未找到 Skydive 桌面代理程序：${binary.path}。请确认已解压完整发布包。`,
        `Skydive desktop agent executable not found: ${binary.path}. Verify you extracted the complete package.`
      );
    }

    // 4. Voice runtime check
    ui.chkRuntime.chips.replaceChildren();
    const rtItems = [
      ["sherpa-onnx-c-api.dll", vrt.sherpa_dll],
      ["onnxruntime.dll", vrt.onnxruntime_dll],
      ["silero_vad.onnx", vrt.silero_vad],
    ];
    for (const [label, ok] of rtItems) {
      ui.chkRuntime.chips.append(
        make("span", { class: "s-skydive-chip", "data-tone": ok ? "ok" : "" }, `${ok ? "✓" : "✕"} ${label}`)
      );
    }
    ui.chkRuntime.chips.hidden = false;
    const isDownloading = vdl.running || vdl.state === "downloading" || vdl.state === "extracting";
    const isDownloadingRuntime = isDownloading && vdl.component === "runtime";
    const isDownloadingAsr = isDownloading && vdl.component !== "runtime";
    if (vrt.ready) {
      setBadge(ui.chkRuntime.badge, "generating", tr("已内置就绪", "Bundled & ready"));
      ui.chkRuntime.detail.textContent = tr(
        `离线语音运行库完整（${vrt.audio_dir}）。`,
        `Offline voice runtime assets are ready (${vrt.audio_dir}).`
      );
      ui.runtimeActions.hidden = true;
    } else if (isDownloadingRuntime) {
      setBadge(
        ui.chkRuntime.badge,
        "reading",
        vdl.state === "extracting" ? tr("正在解压…", "Extracting…") : tr("修复中…", "Repairing…")
      );
      ui.chkRuntime.detail.textContent = tr(
        `正在后台从镜像下载并校验语音底座文件（${vrt.audio_dir}），完成后自动就绪。`,
        `Repairing voice runtime assets from verified mirrors into ${vrt.audio_dir}.`
      );
      ui.runtimeActions.hidden = false;
      ui.repairRuntimeBtn.textContent = tr("正在修复语音底座…", "Repairing voice runtime…");
      ui.repairRuntimeBtn.disabled = true;
    } else {
      setBadge(ui.chkRuntime.badge, "error", tr("运行库缺失", "Missing files"));
      ui.chkRuntime.detail.textContent = tr(
        `语音底座不完整（${vrt.audio_dir}），可点击下方按钮自动从镜像补全；文字浮窗模式仍可使用。`,
        `Voice runtime is incomplete (${vrt.audio_dir}); click below to repair from verified mirrors, or use Text HUD mode.`
      );
      ui.runtimeActions.hidden = false;
      ui.repairRuntimeBtn.textContent = tr("一键修复语音底座", "Repair voice runtime");
      ui.repairRuntimeBtn.disabled = isDownloading || busyAction === "install";
    }

    // 5. SenseVoice ASR model + download progress
    ui.chkAsr.chips.hidden = true;
    if (asr.sensevoice_ready) {
      setBadge(ui.chkAsr.badge, "generating", tr("已安装", "Installed"));
      ui.chkAsr.detail.textContent = tr(
        `SenseVoice-Small INT8 已就绪（${asr.sensevoice_dir}），纯 CPU 运行、0 VRAM 占用。`,
        `SenseVoice-Small INT8 is installed (${asr.sensevoice_dir}); runs on CPU with 0 VRAM.`
      );
      ui.installVoiceBtn.textContent = tr("重新下载 / 修复模型", "Redownload / repair");
      ui.installVoiceBtn.classList.remove("s-skydive-btn-primary");
      ui.installVoiceBtn.disabled = isDownloading || busyAction === "install";
    } else if (asr.qwen3_ready) {
      setBadge(ui.chkAsr.badge, "generating", tr("已安装 (Qwen3-ASR)", "Installed (Qwen3-ASR)"));
      ui.chkAsr.detail.textContent = tr(
        "检测到本地 Qwen3-ASR 模型；也可一键安装轻量的 SenseVoice-Small INT8（CPU 0 显存）。",
        "Local Qwen3-ASR detected; you may also install lightweight CPU SenseVoice-Small INT8."
      );
      ui.installVoiceBtn.textContent = tr("一键下载 SenseVoice (~156 MB)", "Download SenseVoice (~156 MB)");
      ui.installVoiceBtn.classList.remove("s-skydive-btn-primary");
      ui.installVoiceBtn.disabled = isDownloading || busyAction === "install";
    } else if (isDownloadingAsr) {
      setBadge(
        ui.chkAsr.badge,
        "reading",
        vdl.state === "extracting" ? tr("正在解压…", "Extracting…") : tr("下载中…", "Downloading…")
      );
      ui.chkAsr.detail.textContent = tr(
        "正在后台下载官方 SenseVoice-Small INT8 模型并校验 SHA-256，完成后自动就绪。",
        "Downloading official SenseVoice-Small INT8 archive and verifying SHA-256 in the background."
      );
      ui.installVoiceBtn.textContent = tr("正在安装语音模型…", "Installing voice model…");
      ui.installVoiceBtn.classList.add("s-skydive-btn-primary");
      ui.installVoiceBtn.disabled = true;
    } else {
      setBadge(ui.chkAsr.badge, "queued", tr("未下载（按需安装）", "Not installed (on demand)"));
      ui.chkAsr.detail.textContent = tr(
        "语音模式（--mic）需要下载官方 SenseVoice-Small INT8（下载约 156 MB，解压约 228 MB，CPU 运行不占显存）。",
        "Voice mode (--mic) requires downloading official SenseVoice-Small INT8 (~156 MB download, ~228 MB unpacked, CPU-only, 0 VRAM)."
      );
      ui.installVoiceBtn.textContent = tr("一键下载 SenseVoice 语音模型 (~156 MB)", "Download SenseVoice Model (~156 MB)");
      ui.installVoiceBtn.classList.add("s-skydive-btn-primary");
      ui.installVoiceBtn.disabled = isDownloading || busyAction === "install";
    }

    const showProgress = isDownloading || vdl.state === "error" || (vdl.state === "done" && vdl.bytes > 0);
    ui.dlProgressWrap.hidden = !showProgress;
    if (showProgress) {
      const pct = Math.max(0, Math.min(100, Number(vdl.percent || 0)));
      ui.dlBar.style.width = `${pct.toFixed(1)}%`;
      ui.dlTrack.setAttribute("aria-valuenow", String(Math.round(pct)));
      const isRuntimeJob = vdl.component === "runtime";
      const stateLabels = {
        downloading: tr(`正在下载 · ${pct.toFixed(1)}%`, `Downloading · ${pct.toFixed(1)}%`),
        extracting: isRuntimeJob
          ? tr("正在解压 sherpa-onnx-c-api.dll 与 onnxruntime.dll…", "Extracting sherpa-onnx-c-api.dll & onnxruntime.dll…")
          : tr("正在解压 model.int8.onnx 与 tokens.txt…", "Extracting model.int8.onnx & tokens.txt…"),
        done: isRuntimeJob
          ? tr("本地语音底座已修复就绪", "Voice runtime repaired")
          : tr("SenseVoice 语音模型已就绪", "SenseVoice voice model installed"),
        error: isRuntimeJob
          ? tr("语音底座修复失败", "Voice runtime repair failed")
          : tr("语音模型下载失败", "Voice model download failed"),
      };
      const sourceTag = vdl.source_label || vdl.source || "";
      const speedTag = vdl.state === "downloading" ? formatSpeed(Number(vdl.speed_bps || 0)) : "";
      const labelParts = [stateLabels[vdl.state] || vdl.message || ""];
      if (sourceTag && sourceTag !== "Auto" && vdl.state !== "error") labelParts.push(sourceTag);
      if (speedTag) labelParts.push(speedTag);
      ui.dlLabel.textContent = labelParts.filter(Boolean).join(" · ");
      ui.dlBytes.textContent =
        vdl.total_bytes > 0
          ? `${formatMiB(vdl.bytes)} / ${formatMiB(vdl.total_bytes)}`
          : vdl.bytes > 0
          ? formatMiB(vdl.bytes)
          : "";
      ui.dlError.hidden = !vdl.error;
      ui.dlError.textContent = vdl.error || "";
    }

    // Safety consent toggles
    ui.togApps.input.checked = Boolean(settings.allowDesktopApps);
    ui.togInput.input.checked = Boolean(settings.allowSystemInput);
    ui.togGate.input.checked = Boolean(settings.confirmGate);
    ui.togAppendOnly.input.checked = Boolean(settings.appendOnlyHistory ?? true);
    ui.togApps.input.disabled = consentBusy;
    ui.togInput.input.disabled = consentBusy;
    ui.togGate.input.disabled = consentBusy;
    ui.togAppendOnly.input.disabled = consentBusy;
    setBadge(
      ui.consentBadge,
      settings.consent_ready ? "generating" : "queued",
      settings.consent_ready ? tr("已授权", "Authorized") : tr("需开启两项授权", "Consent required")
    );
    ui.settingsPathEl.textContent = tr("配置文件：", "Settings file: ") + (settings.settings_path || "data/KV-Dive.settings.json");

    // Launch buttons & prerequisites
    const commonMissing = [];
    if (!binary.found) commonMissing.push(tr("缺少 Skydive 桌面代理程序", "Skydive desktop agent missing"));
    if (!kvmem.health_ok) commonMissing.push(tr("需先启动本地 KVMem 服务", "Start local KVMem service first"));
    if (!settings.consent_ready) commonMissing.push(tr("需勾选上方两项桌面安全授权", "Enable both desktop consent switches"));

    const micMissing = [...commonMissing];
    if (!vrt.ready) micMissing.push(tr("语音运行库不完整", "Voice runtime incomplete"));
    if (!asr.ready) micMissing.push(tr("需先一键下载 SenseVoice 语音模型", "Download SenseVoice ASR model first"));

    const canStartChat = !proc.running && !busyAction && commonMissing.length === 0;
    const canStartMic = !proc.running && !busyAction && micMissing.length === 0;

    ui.startMicBtn.textContent =
      busyAction === "mic" ? tr("正在启动语音模式…", "Starting Voice Mode…") : tr("启动语音模式 (--mic)", "Start Voice Mode (--mic)");
    ui.startChatBtn.textContent =
      busyAction === "chat" ? tr("正在启动文字浮窗…", "Starting Text HUD…") : tr("启动文字浮窗模式 (--chat)", "Start Text HUD (--chat)");
    ui.stopBtn.textContent =
      busyAction === "stop" ? tr("正在停止…", "Stopping…") : tr("停止 Skydive", "Stop Skydive");

    ui.startMicBtn.disabled = !canStartMic;
    ui.startChatBtn.disabled = !canStartChat;
    ui.stopBtn.disabled = !proc.running || Boolean(busyAction);

    if (!proc.running && (commonMissing.length > 0 || micMissing.length > 0)) {
      ui.prereqHint.hidden = false;
      if (commonMissing.length > 0) {
        ui.prereqHint.textContent =
          tr("启动前请先完成：", "Before launching: ") + commonMissing.join(tr("；", "; ")) + "。";
      } else {
        ui.prereqHint.textContent =
          tr("文字浮窗模式（--chat）已可启动；语音模式（--mic）还需：", "Text HUD (--chat) is ready; Voice Mode (--mic) also needs: ") +
          micMissing.join(tr("；", "; ")) +
          "。";
      }
    } else {
      ui.prereqHint.hidden = true;
    }

    // Live process status & logs
    if (proc.running) {
      setBadge(ui.runBadge, "generating", tr("运行中", "Running"));
      ui.metaState.dd.textContent = tr("运行中", "Running");
    } else if (proc.exit_code !== null && proc.exit_code !== undefined) {
      setBadge(ui.runBadge, proc.exit_code === 0 ? "" : "error", tr("已退出", "Exited"));
      ui.metaState.dd.textContent = tr("已退出", "Exited");
    } else {
      setBadge(ui.runBadge, "", tr("未启动", "Stopped"));
      ui.metaState.dd.textContent = tr("未启动", "Stopped");
    }
    ui.metaMode.dd.textContent = proc.mode ? `--${proc.mode}` : "—";
    ui.metaPid.dd.textContent = proc.pid ? String(proc.pid) : "—";
    ui.metaStarted.dd.textContent = formatTime(proc.started_at);
    ui.metaExit.dd.textContent = proc.exit_code !== null && proc.exit_code !== undefined ? String(proc.exit_code) : "—";

    const lines = Array.isArray(proc.recent_logs) ? proc.recent_logs : [];
    ui.logCount.textContent = tr(`${lines.length} 行`, `${lines.length} lines`);
    const stickBottom = ui.logsPre.scrollHeight - ui.logsPre.clientHeight - ui.logsPre.scrollTop < 24;
    ui.logsPre.textContent = lines.length
      ? lines.join("\n")
      : tr("暂无 Skydive 运行日志。启动语音或文字浮窗模式后，实时输出将显示在此处。", "No Skydive logs yet. Start Voice or Text HUD mode to see live output here.");
    if (stickBottom) ui.logsPre.scrollTop = ui.logsPre.scrollHeight;
  }

  async function handleConsentChange(key, value) {
    if (consentBusy) return;
    consentBusy = true;
    renderState();
    try {
      const updated = await postSkydive("consent", { [key]: Boolean(value) });
      state = updated;
      const needsRestart = key === "appendOnlyHistory" && Boolean(updated?.process?.running);
      setNotice(
        "ok",
        needsRestart
          ? tr("历史模式配置已保存，请重启 Skydive 生效。", "History mode saved; restart Skydive to apply.")
          : tr("安全授权配置已保存。", "Safety consent settings saved.")
      );
    } catch (err) {
      setNotice("error", err.message || String(err));
      await fetchStatus(true);
    } finally {
      consentBusy = false;
      renderState();
    }
  }

  async function handleInstallVoice(component = "all") {
    if (busyAction) return;
    const targetComponent = component === "runtime" || component === "asr" ? component : "all";
    const force = targetComponent === "runtime" ? false : Boolean(state?.asr?.sensevoice_ready);
    busyAction = "install";
    renderState();
    try {
      const res = await postSkydive("install-voice", { component: targetComponent, force });
      if (res.already_installed) {
        setNotice(
          "ok",
          targetComponent === "runtime"
            ? tr("本地语音底座已完整，无需修复。", "Voice runtime is already complete.")
            : tr("SenseVoice 语音模型已存在，无需重复下载。", "SenseVoice model is already installed.")
        );
      } else {
        setNotice(
          "info",
          targetComponent === "runtime"
            ? tr("已开始后台修复语音底座（sherpa-onnx + Silero VAD），进度将实时更新。", "Started repairing voice runtime (sherpa-onnx + Silero VAD) in the background.")
            : tr("已开始后台下载 SenseVoice-Small INT8（自动测速择优镜像），进度将实时更新。", "Started SenseVoice-Small INT8 download with automatic mirror selection.")
        );
      }
      await fetchStatus(true);
    } catch (err) {
      setNotice("error", err.message || String(err));
    } finally {
      busyAction = "";
      renderState();
    }
  }

  async function handleStart(mode) {
    if (busyAction) return;
    busyAction = mode;
    setNotice(null, "");
    renderState();
    try {
      const updated = await postSkydive("start", {
        mode,
        confirmGate: Boolean(state?.settings?.confirmGate ?? true),
        appendOnlyHistory: Boolean(state?.settings?.appendOnlyHistory ?? true),
      });
      state = updated;
      setNotice(
        "ok",
        mode === "mic"
          ? tr("Skydive 语音模式（--mic）已启动。按 Alt+Space 打开指令栏，Alt+Shift+S 紧急停止。", "Skydive Voice Mode (--mic) started. Press Alt+Space for Spotlight, Alt+Shift+S for emergency stop.")
          : tr("Skydive 文字浮窗模式（--chat）已启动。按 Alt+Space 打开指令栏，Alt+Shift+S 紧急停止。", "Skydive Text HUD Mode (--chat) started. Press Alt+Space for Spotlight, Alt+Shift+S for emergency stop.")
      );
    } catch (err) {
      setNotice("error", err.message || String(err));
    } finally {
      busyAction = "";
      renderState();
      schedulePoll();
    }
  }

  async function handleStop() {
    if (busyAction) return;
    busyAction = "stop";
    renderState();
    try {
      const updated = await postSkydive("stop", {});
      state = updated;
      const irqMsg = updated.interrupt_sent
        ? tr("（已同步发送 /v1/kv/interrupt 急停信号）", " (sent /v1/kv/interrupt)")
        : "";
      setNotice("ok", tr("Skydive 已停止", "Skydive stopped") + irqMsg + "。");
    } catch (err) {
      setNotice("error", err.message || String(err));
    } finally {
      busyAction = "";
      renderState();
    }
  }

  function isVisible() {
    return !view.hidden && !document.hidden;
  }

  function schedulePoll() {
    clearTimeout(pollTimer);
    if (!isVisible()) return;
    const fast = Boolean(
      state?.process?.running ||
      state?.voice_download?.running ||
      state?.voice_download?.state === "downloading" ||
      state?.voice_download?.state === "extracting"
    );
    pollTimer = setTimeout(() => fetchStatus(false), fast ? 1000 : 3000);
  }

  async function fetchStatus(manual = false) {
    clearTimeout(pollTimer);
    if (!manual && !isVisible()) return;
    activeFetch?.abort();
    const ctrl = (activeFetch = new AbortController());
    const timeout = setTimeout(() => ctrl.abort(), 5000);
    try {
      const resp = await fetch("/api/skydive/status", { cache: "no-store", signal: ctrl.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (data && data.schema_version === 1) {
        state = data;
        renderState();
      }
    } catch (err) {
      if (err?.name !== "AbortError" && manual) {
        setNotice("error", tr("刷新 Skydive 状态失败：", "Failed to refresh Skydive status: ") + (err.message || String(err)));
      }
    } finally {
      clearTimeout(timeout);
      if (activeFetch === ctrl) activeFetch = null;
      schedulePoll();
    }
  }

  function wake() {
    if (!isVisible()) {
      clearTimeout(pollTimer);
      activeFetch?.abort();
      return;
    }
    fetchStatus(false);
  }

  buildLayout();
  window.addEventListener("kvmem-page-change", wake);
  window.addEventListener("kvmem-language-change", applyStaticCopy);
  document.addEventListener("visibilitychange", wake);
  window.addEventListener("pagehide", () => {
    clearTimeout(pollTimer);
    activeFetch?.abort();
  });
  window.addEventListener("pageshow", wake);
  if (isVisible()) fetchStatus(false);

  document.documentElement.dataset.skydiveReady = "true";
})();
