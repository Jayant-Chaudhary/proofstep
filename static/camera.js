// Phone camera -> UNO Q. getUserMedia -> canvas resize -> binary JPEG over WSS.
// Frame envelope: uint32 frame_id | float64 capture_ts_ms (board epoch) | JPEG bytes (LE).
(() => {
  const $ = (id) => document.getElementById(id);
  const video = $("video"), statusEl = $("status");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  let ws = null, stream = null, timer = null, wakeLock = null, retry = null;
  let frameId = 0, offset = 0, bestRtt = Infinity, encoding = false;
  let sent = 0, localDrops = 0, sentTimes = [], lastErr = "";
  const MAX_BUFFERED = 256 * 1024;

  function log() {
    const t = sentTimes;
    const fps = t.length > 1 ? ((t.length - 1) * 1000 / (t[t.length - 1] - t[0])).toFixed(1) : "0";
    statusEl.textContent =
      `ws: ${ws ? ["connecting", "open", "closing", "closed"][ws.readyState] : "none"}\n` +
      `camera: ${video.videoWidth}x${video.videoHeight} -> send ${canvas.width}x${canvas.height}\n` +
      `sent: ${sent}  send fps: ${fps}  local drops: ${localDrops}\n` +
      `clock offset: ${offset.toFixed(1)} ms (rtt ${isFinite(bestRtt) ? bestRtt.toFixed(1) : "?"} ms)\n` +
      (window.isSecureContext ? "" : "WARNING: not a secure context — camera blocked; use https://\n") +
      lastErr;
  }

  function connect() {
    return new Promise((resolve, reject) => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const sock = ws = new WebSocket(`${proto}://${location.host}/ws/camera`);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => { syncClock(); resolve(); };
      ws.onerror = () => { lastErr = "websocket error"; reject(); };
      // A failed attempt fires both onerror and onclose: only onclose of the current socket retries,
      // and only one retry can be pending, so an outage never multiplies connections.
      ws.onclose = () => { if (sock !== ws) return; log(); scheduleReconnect(); };
      ws.onmessage = (ev) => {
        const m = JSON.parse(ev.data);
        if (m.type === "sync") {
          const t1 = Date.now(), rtt = t1 - m.t0;
          if (rtt < bestRtt) { bestRtt = rtt; offset = m.ts - (m.t0 + t1) / 2; }
        }
      };
    });
  }

  function syncClock() {
    bestRtt = Infinity;
    for (let i = 0; i < 10; i++) {
      setTimeout(() => ws && ws.readyState === 1 &&
        ws.send(JSON.stringify({ type: "sync", t0: Date.now() })), i * 150);
    }
    setTimeout(() => ws && ws.readyState === 1 &&
      ws.send(JSON.stringify({ type: "sync_result", rtt: bestRtt, offset })), 1700);
  }

  function scheduleReconnect() {
    if (timer && !retry) retry = setTimeout(reconnect, 1000);
  }

  async function reconnect() {
    retry = null;
    if (!timer) return;
    try { await connect(); lastErr = ""; } catch { /* onclose schedules the next try */ }
  }

  function sendFrame() {
    if (!ws || ws.readyState !== 1 || !video.videoWidth) return;
    if (encoding || ws.bufferedAmount > MAX_BUFFERED) { localDrops++; return; }  // drop, never queue
    const w = +$("widthIn").value || 640;
    const h = Math.round(w * video.videoHeight / video.videoWidth);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ts = Date.now() + offset;   // capture timestamp on the board's clock
    ctx.drawImage(video, 0, 0, w, h);
    encoding = true;
    canvas.toBlob(async (blob) => {
      try {
        const jpeg = await blob.arrayBuffer();
        const buf = new Uint8Array(12 + jpeg.byteLength);
        const dv = new DataView(buf.buffer);
        dv.setUint32(0, frameId++ >>> 0, true);
        dv.setFloat64(4, ts, true);
        buf.set(new Uint8Array(jpeg), 12);
        if (ws.readyState === 1) { ws.send(buf.buffer); sent++; }
        sentTimes.push(performance.now());
        if (sentTimes.length > 30) sentTimes.shift();
      } finally { encoding = false; }
    }, "image/jpeg", +$("qIn").value || 0.8);
  }

  async function start() {
    lastErr = "";
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 },
                 height: { ideal: 1080 }, frameRate: { ideal: 30 } },
      });
      video.srcObject = stream;
      await video.play();
      await connect();
      timer = setInterval(sendFrame, 1000 / (+$("fpsIn").value || 15));
      setInterval(log, 500);
      setInterval(() => ws && ws.readyState === 1 && syncClock(), 30000);
      try { wakeLock = await navigator.wakeLock.request("screen"); } catch { /* optional */ }
      $("startBtn").disabled = true; $("stopBtn").disabled = false;
    } catch (e) {
      lastErr = "start failed: " + (e && e.message ? e.message : e);
    }
    log();
  }

  function stop() {
    clearInterval(timer); timer = null;
    clearTimeout(retry); retry = null;
    if (ws) ws.close();
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (wakeLock) wakeLock.release();
    $("startBtn").disabled = false; $("stopBtn").disabled = true;
    log();
  }

  $("startBtn").onclick = start;
  $("stopBtn").onclick = stop;
  $("previewChk").onchange = (e) => { video.style.display = e.target.checked ? "" : "none"; };
  $("fpsIn").onchange = () => { if (timer) { clearInterval(timer); timer = setInterval(sendFrame, 1000 / (+$("fpsIn").value || 15)); } };
  log();
})();
