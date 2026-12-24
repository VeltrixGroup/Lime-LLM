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
import { onUnmounted, reactive, ref } from "vue";
import { api } from "../api";

const ID_LEN = 12;

export function useLive({ autostart = false, withFeed = false } = {}) {
  const sessions = ref([]); // [{id, filename, camera_id, running, error, people}]
  const frames = reactive({}); // session id -> { url, meta }
  const feed = ref([]);
  const state = ref("connecting"); // connecting | live | unavailable | idle
  let ws = null;
  let poll = null;
  let closed = false;
  let retry = null;
  let focus = null; // session id of the camera shown large (null: tiles only)
  let hires = false; // zoomed in on it: send it at full resolution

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
      if (closed) return false;
      sessions.value = list;
      // Drop frames of sessions that no longer exist (restart = new ids).
      const ids = new Set(list.map((s) => s.id));
      for (const id of Object.keys(frames)) {
        if (!ids.has(id)) {
          URL.revokeObjectURL(frames[id].url);
          delete frames[id];
        }
      }
      // Recover from an earlier failed poll as soon as the server answers.
      if (!list.length) state.value = "idle";
      else state.value = ws && ws.readyState === WebSocket.OPEN ? "live" : "connecting";
      return true;
    } catch (err) {
      if (!closed) state.value = "unavailable";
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

  function connect() {
    if (closed) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const sock = new WebSocket(`${proto}://${location.host}/live/api/ws/frames?mode=meta&flow=1`);
    ws = sock;
    ws.binaryType = "arraybuffer";
    let received = 0; // binary messages on this socket, for the acks
    ws.onopen = () => {
      state.value = "live";
      sendFocus(); // also after a reconnect: the server starts from scratch
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "feed" && withFeed) {
            // A reconnect resends the server's buffer: skip items we already have.
            const seen = new Set(feed.value.map((f) => `${f.ts}-${f.seq}`));
            const fresh = msg.items.filter((f) => !seen.has(`${f.ts}-${f.seq}`)).reverse();
            if (fresh.length) feed.value = [...fresh, ...feed.value].slice(0, 30);
          }
        } catch { /* ignore */ }
        return;
      }
      received += 1;
      if (sock.readyState === WebSocket.OPEN) sock.send(`{"ack":${received}}`);
      const buf = ev.data;
      if (buf.byteLength <= ID_LEN + 4) return;
      const id = new TextDecoder().decode(buf.slice(0, ID_LEN));
      const len = new DataView(buf, ID_LEN, 4).getUint32(0);
      const meta = JSON.parse(new TextDecoder().decode(buf.slice(ID_LEN + 4, ID_LEN + 4 + len)));
      const blob = new Blob([buf.slice(ID_LEN + 4 + len)], { type: "image/jpeg" });
      const prev = frames[id];
      frames[id] = { url: URL.createObjectURL(blob), meta };
      if (prev) URL.revokeObjectURL(prev.url);
    };
    ws.onclose = () => {
      if (closed) return;
      retry = setTimeout(connect, 2000);
    };
  }

  // Start the store's cameras when none run (at most once a minute): also
  // after the server restarted while this page stayed open.
  let lastAutostart = 0;
  async function autostartIfIdle() {
    if (!autostart || closed || sessions.value.length) return;
    if (Date.now() - lastAutostart < 60000) return;
    lastAutostart = Date.now();
    try {
      await start();
    } catch {
      /* no cameras yet / remote edge — the page shows why */
    }
  }

  async function init() {
    // Poll and connect even if the first answer failed (server restarting):
    // the page used to stay "unavailable" for the rest of the day.
    if (await loadSessions()) await autostartIfIdle();
    if (closed) return; // left the page while we were waiting
    connect();
    poll = setInterval(async () => {
      if (await loadSessions()) await autostartIfIdle();
    }, 5000);
  }

  onUnmounted(() => {
    closed = true;
    clearInterval(poll);
    clearTimeout(retry);
    if (ws) ws.close();
    for (const f of Object.values(frames)) URL.revokeObjectURL(f.url);
  });

  return { sessions, frames, feed, state, init, start, loadSessions, setFocus, setHires };
}
