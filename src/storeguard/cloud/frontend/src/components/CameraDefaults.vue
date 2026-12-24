<script setup>
import { onMounted, reactive, ref } from "vue";
import { api } from "../api";
import { setStatus } from "../store";

const DEFAULT_PATH = "/ch1/main/av_stream";
const d = reactive({ username: "", password: "", port: 554, stream_path: DEFAULT_PATH });

// Keep only the path if a whole rtsp://host:port/... link is pasted in.
function onlyPath(value) {
  let v = (value || "").trim();
  const m = v.match(/^[a-z]+:\/\/[^/]*(\/.*)?$/i);
  if (m) v = m[1] || "";
  if (!v) return DEFAULT_PATH;
  return v.startsWith("/") ? v : "/" + v;
}
const passwordSet = ref(false);
let saved = {}; // as last loaded: Save restarts the cameras only if this changes

async function load() {
  try {
    const cfg = await api("/api/settings/camera-defaults");
    Object.assign(d, { username: cfg.username, password: "", port: cfg.port, stream_path: cfg.stream_path });
    saved = { username: cfg.username, port: cfg.port, stream_path: cfg.stream_path };
    passwordSet.value = cfg.password_set;
  } catch (err) {
    setStatus(err.message, true);
  }
}
async function save() {
  const body = { ...d, port: Number(d.port) || 554, stream_path: onlyPath(d.stream_path) };
  const changed = Boolean(d.password) || body.username !== saved.username
    || body.port !== saved.port || body.stream_path !== saved.stream_path;
  try {
    await api("/api/settings/camera-defaults", { method: "PUT", body });
    // Running cameras keep the old login until they restart: restart them,
    // so a fixed password takes effect now — but not when nothing changed.
    let restarted = false;
    try {
      const live = changed ? await api("/live/api/sessions") : { sessions: [] };
      if ((live.sessions || []).length) {
        await api("/live/api/session/cloud", { method: "POST", body: {} });
        restarted = true;
      }
    } catch { /* detection isn't on this PC */ }
    setStatus(restarted ? "Доступ к камерам сохранён, камеры перезапущены" : "Доступ к камерам сохранён");
    load();
  } catch (err) {
    setStatus(err.message, true);
  }
}
onMounted(load);
</script>

<template>
  <section class="card">
    <div class="card-head"><strong class="card-title">Доступ к камерам</strong>
      <span class="muted" style="font-size: 13px">{{ passwordSet ? "пароль сохранён" : "пароль не задан" }}</span></div>
    <span class="hint">Общий логин и пароль — для камер, у которых не задан свой. Камера добавляется по IP-адресу, ссылка собирается сама. При сохранении применяется к этим камерам; камеры со своим логином не меняются.</span>
    <form style="display: flex; flex-direction: column; gap: 14px" @submit.prevent="save">
      <div class="grid2">
        <label class="field light">Логин<input v-model.trim="d.username" type="text" autocomplete="off" /></label>
        <label class="field light">Пароль<input v-model="d.password" type="password" :placeholder="passwordSet ? 'не менять' : ''" autocomplete="new-password" /></label>
        <label class="field light">Порт RTSP<input v-model.number="d.port" type="number" min="1" max="65535" /></label>
        <label class="field light">Путь потока<input v-model.trim="d.stream_path" type="text" :placeholder="DEFAULT_PATH" @blur="d.stream_path = onlyPath(d.stream_path)" />
          <span class="hint">Только путь, без rtsp:// и IP — например {{ DEFAULT_PATH }}</span></label>
      </div>
      <!-- Below the fields, as on the other settings forms: as a fifth grid cell
           it sat level with the labels, half above the inputs. -->
      <div class="actions"><button class="btn primary" type="submit">Сохранить</button></div>
    </form>
  </section>
</template>
