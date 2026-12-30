// Monitoring dashboard (laptop). Receives JSON state (~10 Hz) and the latest phone JPEG
// (~5 Hz) from the UNO Q and draws marker/hand/zone overlays client-side.
(() => {
  const $ = (id) => document.getElementById(id);
  const canvas = $("feed"), ctx = canvas.getContext("2d");
  let ws = null, state = null, frame = null, audio = null;
  const alerted = new Map();  // issue key -> last beep time
  const BOX_COLORS = { A: "#5b8def", B: "#e8a33d", C: "#a77bd6" };

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/dashboard`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => setConn(true);
    ws.onclose = () => { setConn(false); setTimeout(connect, 1000); };
    ws.onmessage = async (ev) => {
      if (typeof ev.data === "string") { state = JSON.parse(ev.data); render(); }
      else {
        const blob = new Blob([new Uint8Array(ev.data, 4)], { type: "image/jpeg" });
        try { frame = await createImageBitmap(blob); draw(); } catch { /* skip bad frame */ }
      }
    };
  }
  function setConn(ok) { $("conn").textContent = ok ? "connected" : "disconnected"; $("conn").className = "badge " + (ok ? "ok" : "bad"); }

  document.querySelectorAll("button[data-cmd]").forEach((b) => b.onclick = () => {
    ensureAudio();
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ cmd: b.dataset.cmd }));
  });

  function ensureAudio() { if (!audio) { try { audio = new AudioContext(); } catch { /* none */ } } }
  document.addEventListener("click", ensureAudio, { once: true });
  function beep(freq = 880, ms = 250) {
    if (!audio || !$("soundChk").checked) return;
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = freq; o.connect(g); g.connect(audio.destination);
    g.gain.setValueAtTime(0.25, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + ms / 1000);
    o.start(); o.stop(audio.currentTime + ms / 1000);
  }

  // ---- drawing --------------------------------------------------------------
  function draw() {
    if (!frame) return;
    if (canvas.width !== frame.width || canvas.height !== frame.height) {
      canvas.width = frame.width; canvas.height = frame.height;
    }
    ctx.drawImage(frame, 0, 0);
    const ov = state && state.overlays;
    if (!ov || !ov.size) return;
    const sx = canvas.width / ov.size[0], sy = canvas.height / ov.size[1];
    const poly = (pts, stroke, fill, lw = 2) => {
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy)));
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      ctx.lineWidth = lw; ctx.strokeStyle = stroke; ctx.stroke();
    };
    ctx.font = "12px system-ui";
    for (const z of ov.zones) {
      poly(z.poly, z.name === "source" ? "#7aa7e0" : "#5fbf8f", "rgba(255,255,255,0.06)", 1.5);
      ctx.fillStyle = "#fff"; ctx.fillText(z.name, z.poly[0][0] * sx + 4, z.poly[0][1] * sy + 14);
    }
    for (const f of ov.footprints) {
      // thin = floor area the zone check uses, thick = the box's top as the camera sees it
      poly(f.poly, BOX_COLORS[f.id] || "#fff", null, 1);
      poly(f.top || f.poly, BOX_COLORS[f.id] || "#fff", null, f.visible ? 3 : 1);
    }
    for (const m of ov.markers) {
      const isBox = m.id >= 10;
      poly(m.corners, isBox ? "#00e5ff" : "#ffd54f", null, 2);
      ctx.fillStyle = isBox ? "#00e5ff" : "#ffd54f";
      ctx.fillText(String(m.id), m.corners[0][0] * sx, m.corners[0][1] * sy - 4);
    }
    const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
      [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
    for (const h of ov.hands) {
      ctx.strokeStyle = "#ff5c8a"; ctx.lineWidth = 2;
      for (const [a, b] of BONES) {
        ctx.beginPath(); ctx.moveTo(h.pts[a][0] * sx, h.pts[a][1] * sy);
        ctx.lineTo(h.pts[b][0] * sx, h.pts[b][1] * sy); ctx.stroke();
      }
      ctx.fillStyle = "#ff5c8a";
      ctx.fillText(`${h.label} ${h.score}`, h.pts[0][0] * sx, h.pts[0][1] * sy + 14);
    }
  }

  // ---- panels ----------------------------------------------------------------
  const esc = (s) => String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

  function render() {
    const s = state, p = s.procedure;
    $("expName").textContent = s.experiment;
    $("modeBadge").textContent = s.mode === "FULL_V0" ? "FULL V0" : "MARKER-ONLY (reduced capability)";
    $("modeBadge").className = "badge " + (s.mode === "FULL_V0" ? "ok" : "warn");
    $("modeBadge").title = s.mode_reason;
    $("statusBadge").textContent = p.status;
    $("statusBadge").className = "badge status-" + p.status;
    $("message").textContent = (s.message ? s.message + " · " : "") +
      (p.started ? "" : `ready check: ${p.ready_reason}`) +
      ` · calibration: ${s.calibration.reason}`;

    // banner: errors first, then uncertainties
    const issues = p.issues || [];
    const errs = issues.filter((i) => i.severity === "error");
    const unc = issues.filter((i) => i.severity !== "error");
    const b = $("banner");
    if (issues.length) {
      const top = errs.length ? errs : unc;
      b.className = "banner " + (errs.length ? "error" : "warn");
      b.innerHTML = top.map((i) => `<div><b>${esc(i.code)}</b> — ${esc(i.message)}<br><span>→ ${esc(i.correction)}</span></div>`).join("");
    } else if (p.status === "COMPLETE") {
      b.className = "banner ok"; b.innerHTML = `<b>PROCEDURE COMPLETE</b> — order: ${p.completion_order.join(" → ")}`;
    } else { b.className = "banner hidden"; }

    const now = performance.now();
    const live = new Set();
    for (const i of errs) {
      const k = i.code + ":" + i.object; live.add(k);
      if (!alerted.has(k) || now - alerted.get(k) > 15000) { beep(); alerted.set(k, now); }
    }
    for (const k of [...alerted.keys()]) if (!live.has(k) && now - alerted.get(k) > 3000) alerted.delete(k);

    $("steps").innerHTML = p.steps.map((st) => {
      const cls = st.state === "VERIFIED" ? "done" : p.active_step === st.id ? "active" : st.available ? "avail" : "locked";
      const fsm = ["WAITING", "GRASPED", "IN_TRANSIT", "PLACE_CHECK", "VERIFIED"]
        .map((x) => `<span class="${x === st.state ? "on" : ""}">${x.replace("_", " ")}</span>`).join("›");
      return `<div class="step ${cls}"><b>Step ${st.id}</b> ${st.object} → ${st.destination}
        <small>${st.depends_on.length ? "after " + st.depends_on.join(",") : "first"} · ${cls}</small>
        <div class="fsm">${fsm}</div></div>`;
    }).join("");

    $("boxes").querySelector("tbody").innerHTML = s.boxes.map((x) => `<tr>
      <td style="color:${BOX_COLORS[x.id] || "inherit"}"><b>${x.id}</b> <small>#${x.marker_id}</small></td>
      <td>${x.zone ?? "—"}</td><td>${x.visible ? "yes" : `<span class="bad">no${x.age_ms != null ? " (" + Math.round(x.age_ms) + "ms)" : ""}</span>`}</td>
      <td>${x.held_by ?? "—"}</td><td><b>${x.action}</b></td><td>${x.speed}</td>
      <td>${x.marker_px == null ? "—" : x.marker_px < 24
        ? `<span class="bad" title="marker small: raise camera Width to 960 or lower the camera">${x.marker_px} ⚠</span>`
        : x.marker_px}</td></tr>`).join("");

    $("hands").textContent = s.hands.length
      ? s.hands.map((h) => `${h.id}${h.visible ? "" : " (lost)"} open=${h.openness ?? "?"} v=${h.speed}`).join(" · ")
      : (s.mode === "FULL_V0" ? "no hands" : "hand recognition disabled");

    const st = s.stats, sm = st.stage_ms || {};
    $("perf").innerHTML = [
      ["receive FPS", st.receive_fps], ["perception FPS", st.perception_fps],
      ["dropped", `${st.frames_dropped} / ${st.frames_received}`],
      ["latency (capture→decision)", st.latency_ms != null ? `${st.latency_ms} ms (p95 ${st.latency_p95_ms})` : "—"],
      ["clock sync ±", st.clock_sync_err_ms != null ? st.clock_sync_err_ms + " ms" : "—"],
      ["stages ms", `dec ${sm.decode} · aruco ${sm.aruco} · logic ${sm.logic} · total ${sm.total}`],
      ["MediaPipe worker", st.hands_worker_ms != null ? `${st.hands_worker_ms} ms/frame (~${(1000 / st.hands_worker_ms).toFixed(1)} Hz)` : "—"],
      ["CPU / RSS", `${st.cpu_pct}% / ${st.rss_mb} MB (avail ${st.mem_avail_mb} MB)`],
      ["calibration", `${s.calibration.valid ? "valid" : "INVALID"}${s.calibration.rms_mm != null ? " · RMS " + s.calibration.rms_mm + " mm" : ""}${s.calibration.size_mm ? " · " + s.calibration.size_mm.map(Math.round).join(" × ") + " mm" : ""}`],
    ].map(([k, v]) => `<div><span>${k}</span><b>${esc(v)}</b></div>`).join("");

    $("events").innerHTML = s.events.slice().reverse().map((e) => {
      const t = e.type;
      const body = t === "action" ? `${e.object_id} ${e.action} ${e.status} · hand ${e.hand_id} · ${e.evidence_quality} · #${e.event_id}`
        : t === "verification" ? `${e.code} ${e.step_id ?? ""} ${e.from ? e.from + "→" + e.to : ""} ${e.reason ?? e.message ?? ""}`
        : `${e.code ?? e.command ?? ""} ${e.message ?? e.result ?? e.reason ?? ""}`;
      return `<div class="ev ev-${t}"><span>${e.seq}</span><b>${t}</b> ${esc(body)}</div>`;
    }).join("");
    if (!frame) draw();
  }

  connect();
})();
