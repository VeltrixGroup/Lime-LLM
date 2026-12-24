// Live camera frames + overlay metadata + event feed from the detection
// process (mounted at /live on the same port). One WebSocket for all
// cameras: binary = 12-byte session id + 4-byte JSON length + JSON + JPEG.
// The page tells the server which camera it shows large ({focus: id}): that
// one comes at full rate, the small tiles at a couple of frames a second.
// While the viewer zooms into it ({hires: true}) it comes at the camera's own
// resolution instead of the 960 px live picture.
// Every binary message is acknowledged ({ack: n}, ?flow=1): the server sends
// no faster than this link carries, so a slow connection gets fewer (and, if
// need be, lighter) frames instead of a picture that falls further behind.
//
// One connection for the whole panel, shared by every page that shows
// cameras. Leaving those pages closes the socket (no video over a slow link
// while you read incidents) but keeps the cameras, the last pictures and the
// feed: coming back shows them at once while the socket reconnects, instead of
// «Подключаемся…» from zero. Nothing here ever restarts the cameras except
// start() (the «Перезапустить» buttons, saving a camera) — and the fallback
// below for a store whose cameras stay stopped.
import { onUnmounted, reactive, ref } from "vue";
import { api } from "../api";

const ID_LEN = 12;
// The store PC starts its cameras by itself a few seconds after it (re)starts.
// Only if the list stays empty this long does a page start them — a page that
// opened during those seconds used to restart every camera a second time.
const AUTOSTART_AFTER_MS = 30000;
// Going from one camera page to the next (Обзор → Камеры) keeps the socket.
const STOP_AFTER_MS = 3000;

function createHub() {
  const sessions = ref([]); // [{id, filename, camera_id, running, error, people}]
  const frames = reactive({}); // session id -> { url, meta }
  const feed = ref([]);
  const state = ref("connecting"); // connecting | live | unavailable | idle
  const users = new Set(); // pages using the connection: {autostart}
  let ws = null;
  let poll = null;
  let retry = null;
  let running = false;
  let focus = null; // session id of the camera shown large (null: tiles only)
  let hires = false; // zoomed in on it: send it at full resolution
  let emptySince = null;
  let lastAutostart = 0;
  let stopTimer = null;

  function sendFocus() {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ focus, hires }));
  }

  function setHires(on) {
    if (Boolean(on) === hires) return;
    hires = Boolean(on);
    sendFocus();
  }

  function setFocus(id) {
    const next = id || null;
    if (next === focus) return;
    focus = next;
    sendFocus();
  }

  async function loadSessions() {
    try {
      const list = (await api("/live/api/sessions")).sessions || [];
      sessions.value = list;
      // Drop frames of sessions that no longer exist (restart = new ids).
      const ids = new Set(list.map((s) => s.id));
      for (const id of Object.keys(frames)) {
        if (!ids.has(id)) {
          URL.revokeObjectURL(frames[id].url);
          delete frames[id];
        }
      }
      emptySince = list.length ? null : emptySince ?? Date.now();
      // Recover from an earlier failed poll as soon as the server answers.
      if (!list.length) state.value = "idle";
      else state.value = ws && ws.readyState === WebSocket.OPEN ? "live" : "connecting";
      return true;
    } catch (err) {
      state.value = "unavailable";
      return false;
    }
  }

  async function start() {
    // Starts every enabled camera of the logged-in store (replaces running ones).
    const res = await api("/live/api/session/cloud", { method: "POST", body: {} });
    feed.value = []; // a restart starts a new event sequence
    await loadSessions();
    return res;
  }

  function onFrame(sock, ev, counter) {
    if (typeof ev.data === "string") {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "feed") {
          // A reconnect resends the server's buffer: skip items we already have.
          const seen = new Set(feed.value.map((f) => `${f.ts}-${f.seq}`));
          const fresh = msg.items.filter((f) => !seen.has(`${f.ts}-${f.seq}`)).reverse();
          if (fresh.length) feed.value = [...fresh, ...feed.value].slice(0, 30);
        }
      } catch { /* ignore */ }
      return;
    }
    counter.received += 1;
    if (sock.readyState === WebSocket.OPEN) sock.send(`{"ack":${counter.received}}`);
    const buf = ev.data;
    if (buf.byteLength <= ID_LEN + 4) return;
    const id = new TextDecoder().decode(buf.slice(0, ID_LEN));
    const len = new DataView(buf, ID_LEN, 4).getUint32(0);
    const meta = JSON.parse(new TextDecoder().decode(buf.slice(ID_LEN + 4, ID_LEN + 4 + len)));
    const blob = new Blob([buf.slice(ID_LEN + 4 + len)], { type: "image/jpeg" });
    const prev = frames[id];
    frames[id] = { url: URL.createObjectURL(blob), meta };
    if (prev) URL.revokeObjectURL(prev.url);
  }

  function connect() {
    if (!running) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const sock = new WebSocket(`${proto}://${location.host}/live/api/ws/frames?mode=meta&flow=1`);
    ws = sock;
    sock.binaryType = "arraybuffer";
    const counter = { received: 0 }; // binary messages on this socket, for the acks
    sock.onopen = () => {
      if (sessions.value.length) state.value = "live";
      sendFocus(); // also after a reconnect: the server starts from scratch
    };
    sock.onmessage = (ev) => onFrame(sock, ev, counter);
    sock.onclose = () => {
      if (ws !== sock || !running) return; // replaced, or closed on purpose
      retry = setTimeout(connect, 2000);
    };
  }

  // Start the store's cameras only when none have run for a while (at most
  // once a minute), e.g. the server was started without its own autostart.
  async function autostartIfIdle() {
    if (!running || ![...users].some((u) => u.autostart) || sessions.value.length) return;
    if (emptySince === null || Date.now() - emptySince < AUTOSTART_AFTER_MS) return;
    if (Date.now() - lastAutostart < 60000) return;
    lastAutostart = Date.now();
    try {
      await start();
    } catch {
      /* no cameras yet / remote edge — the page shows why */
    }
  }

  async function init() {
    if (running) return; // already connected for another page
    running = true;
    // Poll and connect even if the first answer failed (server restarting):
    // the page used to stay "unavailable" for the rest of the day.
    connect();
    poll = setInterval(async () => {
      if (running && (await loadSessions())) await autostartIfIdle();
    }, 5000);
    if (await loadSessions()) await autostartIfIdle();
  }

  function stop() {
    // Last page with cameras left: no more video, but keep what we have —
    // marked stale, so a picture from minutes ago is never taken for live.
    running = false;
    for (const f of Object.values(frames)) f.stale = true;
    clearInterval(poll);
    clearTimeout(retry);
    const sock = ws;
    ws = null;
    if (sock) sock.close();
    focus = null;
    hires = false;
  }

  function use(user) {
    users.add(user);
    clearTimeout(stopTimer);
  }

  function release(user) {
    users.delete(user);
    if (users.size) return;
    setFocus(null); // nothing shown large any more: tiles only until stop()
    setHires(false);
    stopTimer = setTimeout(stop, STOP_AFTER_MS);
  }

  return { sessions, frames, feed, state, init, start, loadSessions, setFocus, setHires, use, release };
}

let hub = null;

export function useLive({ autostart = false } = {}) {
  if (!hub) hub = createHub();
  const h = hub;
  const user = { autostart };
  h.use(user);
  onUnmounted(() => h.release(user));
  return {
    sessions: h.sessions, frames: h.frames, feed: h.feed, state: h.state,
    init: h.init, start: h.start, loadSessions: h.loadSessions,
    setFocus: h.setFocus, setHires: h.setHires,
  };
}
