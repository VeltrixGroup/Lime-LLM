<script setup>
import { computed, onMounted, reactive, ref } from "vue";
import { api } from "../api";
import { setStatus } from "../store";
import Modal from "./Modal.vue";

const props = defineProps({ camera: Object, sessionId: String });
const emit = defineEmits(["close", "saved"]);

const isNew = !props.camera;
const cam = props.camera || {};
const TYPES = [
  { key: "hikvision", label: "Hikvision" },
  { key: "onvif", label: "ONVIF — другие марки" },
  { key: "rtsp", label: "Ссылка RTSP" },
];
const form = reactive({
  name: cam.name || "",
  kind: cam.kind || "hikvision",
  ip: cam.ip || "",
  source: cam.kind === "rtsp" ? cam.source || "" : "",
  port: cam.port || "",
  stream_path: cam.stream_path || "",
  onvif_port: cam.onvif_port || "",
  stream: cam.stream || "main",
  ownLogin: Boolean(cam.username),
  username: cam.username || "",
  password: "",
  process_every: cam.process_every || 1,
  analysis_fps: cam.analysis_fps ?? null,
  enabled: props.camera ? props.camera.enabled : true,
});
// Frames a second the AI looks at; null = the store's default (12). A 25 fps
// camera can only be analysed at 25/n (every 2nd, 3rd... frame: see
// stream.min_frame_gap), so only rates that really happen are offered.
const FPS = [
  { value: null, label: "Обычно — 12 кадров/с (касса, зал)" },
  { value: 25, label: "25 — каждый кадр (вдвое тяжелее)" },
  { value: 8, label: "8 — вход и выход, улица" },
  { value: 6, label: "6" },
  { value: 5, label: "5 — склад, подсобка" },
];
// A rate set some other way (the API) stays selectable.
if (cam.analysis_fps && !FPS.some((f) => f.value === cam.analysis_fps)) {
  FPS.push({ value: cam.analysis_fps, label: String(cam.analysis_fps) });
}
const shared = ref(null); // the store's shared login ("Доступ к камерам")
const check = ref(null); // { ok, stage, message } of the last check
onMounted(async () => {
  try {
    shared.value = await api("/api/settings/camera-defaults");
  } catch { /* the form works without it */ }
});

// What goes to the server: only the fields of the chosen type.
function connection() {
  const c = { kind: form.kind };
  if (form.kind === "rtsp") {
    c.source = form.source;
    return c;
  }
  c.ip = form.ip;
  c.stream = form.stream;
  if (form.kind === "hikvision") {
    c.port = Number(form.port) || null;
    c.stream_path = form.stream_path;
  } else {
    c.onvif_port = Number(form.onvif_port) || null;
  }
  c.username = form.ownLogin ? form.username : "";
  if (form.ownLogin && form.password) c.password = form.password;
  return c;
}

// Zone roles go by the name's first word (what the detector understands).
const KINDS = [
  { prefix: "checkout", label: "Касса", color: "#B6F24A", hint: "где покупатель оплачивает" },
  { prefix: "shelf", label: "Полка", color: "#8AB4FF", hint: "товар — для воронки и краж" },
  { prefix: "exit", label: "Выход", color: "#FF8F5A", hint: "вынос без оплаты" },
  { prefix: "cashier", label: "Место кассира", color: "#C792FF", hint: "за кассой — кто стоит здесь, тот кассир: телефон, бездействие. Необязательно: пока зон нет ни на одной камере, кассиром считается тот, кто 10 мин стоит на одном месте (это догадка — зона точнее)" },
  { prefix: "staff", label: "Служебная зона", color: "#FFC53D", hint: "склад, подсобка — новые лица сотрудников" },
];
const kindOf = (name) => KINDS.find((k) => name.toLowerCase().startsWith(k.prefix)) || { label: "Зона", color: "#B9C2B2" };
const zones = ref((props.camera?.zones || []).map((z) => ({ name: z.name, points: z.points.map((p) => [...p]) })));
const active = ref(zones.value.length ? 0 : -1);
const tab = ref(isNew ? "main" : "main");
const testing = ref(false);
const busy = ref(false);
const snapshot = props.sessionId ? `/live/api/session/${props.sessionId}/snapshot.jpg?t=${Date.now()}` : null;

function addZone(kind) {
  const n = zones.value.filter((z) => z.name.startsWith(kind.prefix)).length + 1;
  zones.value.push({ name: `${kind.prefix} ${kind.label} ${n}`, points: [] });
  active.value = zones.value.length - 1;
}
function clickCanvas(e) {
  if (active.value < 0) return;
  const r = e.currentTarget.getBoundingClientRect();
  const x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  const y = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
  zones.value[active.value].points.push([Number(x.toFixed(4)), Number(y.toFixed(4))]);
}
const polys = computed(() => zones.value.map((z, i) => ({
  i, color: kindOf(z.name).color, pts: z.points.map((p) => `${p[0] * 100},${p[1] * 100}`).join(" "), z,
})));

async function save() {
  const bad = zones.value.find((z) => z.points.length < 3);
  if (bad) return setStatus(`В зоне «${bad.name}» нужно минимум 3 точки`, true);
  busy.value = true;
  try {
    const base = {
      name: form.name, process_every: Number(form.process_every) || 1, analysis_fps: form.analysis_fps,
      enabled: form.enabled, ...connection(),
    };
    let saved;
    if (isNew) {
      saved = await api("/api/cameras", { method: "POST", body: { ...base, zones: zones.value } });
    } else {
      saved = await api(`/api/cameras/${props.camera.id}`, { method: "PATCH", body: base });
      await api(`/api/cameras/${props.camera.id}/zones`, { method: "PUT", body: { zones: zones.value } });
    }
    setStatus(isNew ? "Камера добавлена" : "Камера сохранена");
    emit("saved", saved);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    busy.value = false;
  }
}

// Checks what is in the form now — before saving, too.
async function test() {
  testing.value = true;
  check.value = null;
  try {
    check.value = await api("/api/cameras/check", {
      method: "POST", body: { ...connection(), camera_id: props.camera?.id || null },
    });
  } catch (err) {
    check.value = { ok: false, message: err.message };
  } finally {
    testing.value = false;
  }
}

async function remove() {
  if (!window.confirm(`Удалить камеру «${props.camera.name}»? История инцидентов сохранится.`)) return;
  try {
    await api(`/api/cameras/${props.camera.id}`, { method: "DELETE" });
    setStatus("Камера удалена");
    emit("saved");
  } catch (err) {
    setStatus(err.message, true);
  }
}
</script>

<template>
  <Modal wide @close="$emit('close')">
    <template #title>{{ isNew ? "Новая камера" : camera.name }}</template>
    <div class="seg">
      <button type="button" :class="{ on: tab === 'main' }" @click="tab = 'main'">Подключение</button>
      <button type="button" :class="{ on: tab === 'zones' }" @click="tab = 'zones'">Зоны · {{ zones.length }}</button>
    </div>

    <form v-if="tab === 'main'" class="form" @submit.prevent="save">
      <label class="field light">Название<input v-model.trim="form.name" type="text" maxlength="120" placeholder="Например, Касса 1–2" /></label>
      <div class="field light">Тип камеры
        <div class="seg" style="margin-top: 6px">
          <button v-for="t in TYPES" :key="t.key" type="button" :class="{ on: form.kind === t.key }"
                  @click="form.kind = t.key; check = null">{{ t.label }}</button>
        </div>
        <span v-if="form.kind === 'onvif'" class="hint">Камера сама сообщит адрес видео. ONVIF должен быть включён в камере.</span>
        <span v-else-if="form.kind === 'rtsp'" class="hint">Для камер, где известна готовая ссылка на поток.</span>
      </div>

      <label v-if="form.kind === 'rtsp'" class="field light">Ссылка на поток
        <input v-model.trim="form.source" type="text" placeholder="rtsp://логин:пароль@192.168.1.64:554/..." required /></label>

      <template v-else>
        <label class="field light">IP-адрес камеры
          <input v-model.trim="form.ip" type="text" inputmode="decimal" placeholder="192.168.1.64" required /></label>
        <div v-if="form.kind === 'hikvision'" class="grid2">
          <label class="field light">Порт RTSP
            <input v-model.number="form.port" type="number" min="1" max="65535" :placeholder="`${shared?.port || 554} (общий)`" /></label>
          <label class="field light">Путь потока
            <input v-model.trim="form.stream_path" type="text" :placeholder="`общий: ${shared?.stream_path || '/ch1/main/av_stream'}`" />
            <span class="hint">Пусто — общий.</span></label>
        </div>
        <div v-else class="grid2">
          <label class="field light">ONVIF-порт
            <input v-model.number="form.onvif_port" type="number" min="1" max="65535" placeholder="80" />
            <span class="hint">Обычно 80; у некоторых камер 8000, 8080 или 2020.</span></label>
        </div>
        <label class="field light">Поток для анализа
          <select v-model="form.stream" class="input">
            <option value="main">Основной — полное разрешение</option>
            <option value="sub">Дополнительный — легче для ПК</option>
          </select>
          <span class="hint">{{ form.stream === "sub"
            ? "В десятки раз легче для компьютера. Лица на нём слишком мелкие — для камер над кассой, склада, улицы."
            : "Нужен, где система узнаёт сотрудников и людей из стоп-листа по лицу: вход, касса сбоку, проходы на уровне глаз." }}</span></label>

        <label style="display: flex; align-items: center; gap: 10px">
          <input v-model="form.ownLogin" type="checkbox" class="big" />Свой логин и пароль для этой камеры</label>
        <span v-if="!form.ownLogin" class="hint">Используется общий логин{{ shared?.username ? ` «${shared.username}»` : "" }} из «Доступ к камерам».</span>
        <div v-else class="grid2">
          <label class="field light">Логин<input v-model.trim="form.username" type="text" autocomplete="off" required /></label>
          <label class="field light">Пароль<input v-model="form.password" type="password" autocomplete="new-password"
                 :placeholder="cam.password_set && cam.username === form.username ? 'не менять' : ''" /></label>
        </div>
        <span v-if="form.kind === 'onvif' && form.ownLogin" class="hint">У Hikvision и многих других камер пользователь ONVIF отдельный — создаётся в настройках камеры, раздел ONVIF.</span>
      </template>

      <div v-if="check" class="card" :style="{ padding: '10px 14px', borderColor: check.ok ? 'var(--accent)' : 'var(--alert)' }">
        <strong :style="{ color: check.ok ? 'var(--accent)' : 'var(--alert)' }">{{ check.ok ? "Подключение работает" : "Не подключается" }}</strong>
        <span style="font-size: 14px">{{ check.message }}</span>
      </div>
      <div class="grid2">
        <label class="field light">Кадров в секунду для анализа
          <select v-model="form.analysis_fps" class="input">
            <option v-for="f in FPS" :key="String(f.value)" :value="f.value">{{ f.label }}</option>
          </select>
          <span class="hint">Меньше — легче для компьютера. Камера отдаёт 25 кадров/с: ИИ берёт каждый 2-й (12), 3-й (8), 4-й (6) или 5-й (5).</span></label>
        <label style="display: flex; align-items: center; gap: 10px; margin-top: 22px"><input v-model="form.enabled" type="checkbox" class="big" />Камера включена</label>
      </div>
      <label v-if="cam.process_every > 1" class="field light">Анализировать каждый N-й кадр (старая настройка)
        <input v-model.number="form.process_every" type="number" min="1" max="100" />
        <span class="hint">Работает вместе с кадрами в секунду. Поставьте 1, если выбрали частоту выше.</span></label>
      <div class="actions" style="justify-content: space-between">
        <div class="actions">
          <button class="btn sm" type="button" :disabled="testing" @click="test">{{ testing ? "Проверяем… до 20 с" : "Проверить подключение" }}</button>
          <button v-if="!isNew" class="btn sm danger-ghost" type="button" @click="remove">Удалить</button>
        </div>
        <button class="btn primary" type="submit" :disabled="busy">Сохранить</button>
      </div>
    </form>

    <div v-else class="form">
      <span class="hint">Выберите зону и кликайте по кадру, чтобы поставить углы. Кассы, полки и выход нужны для воронки и краж; место кассира — чтобы кассир определялся сразу (без зон — догадка через 10 минут на одном месте); служебные зоны — чтобы система находила новых сотрудников.</span>
      <div class="actions">
        <button v-for="k in KINDS" :key="k.prefix" class="btn sm" type="button" :title="k.hint" @click="addZone(k)">
          <span class="dot" :style="{ background: k.color }"></span>+ {{ k.label }}</button>
      </div>
      <div class="video" style="aspect-ratio: 16 / 9; cursor: crosshair; border-radius: 12px" @click="clickCanvas">
        <img v-if="snapshot" class="frame" :src="snapshot" alt="" style="object-fit: fill" />
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" style="position: absolute; inset: 0; width: 100%; height: 100%">
          <polygon v-for="p in polys" :key="p.i" :points="p.pts" :fill="p.color + '33'" :stroke="p.color"
                   :stroke-width="p.i === active ? 0.6 : 0.3" vector-effect="non-scaling-stroke" />
          <template v-for="p in polys" :key="'c' + p.i">
            <circle v-for="(pt, j) in p.z.points" :key="j" :cx="pt[0] * 100" :cy="pt[1] * 100" r="0.7" :fill="p.color" />
          </template>
        </svg>
        <span v-if="!snapshot" class="faint" style="position: absolute; left: 12px; bottom: 10px; font-size: 12px">Кадр появится, когда камера будет в сети</span>
      </div>
      <div v-for="(z, i) in zones" :key="i" style="display: flex; gap: 8px; align-items: center">
        <button type="button" class="btn sm" :style="{ borderColor: i === active ? kindOf(z.name).color : undefined }" @click.stop="active = i">
          <span class="dot" :style="{ background: kindOf(z.name).color }"></span>{{ kindOf(z.name).label }}</button>
        <input v-model="z.name" class="input sm" style="flex: 1" />
        <span class="mono muted" style="font-size: 12px; width: 70px">{{ z.points.length }} точ.</span>
        <button class="btn sm" type="button" @click="z.points.pop()" :disabled="!z.points.length">↶</button>
        <button class="btn sm danger-ghost" type="button" @click="zones.splice(i, 1); active = zones.length - 1">×</button>
      </div>
      <div class="actions" style="justify-content: flex-end">
        <button class="btn primary" type="button" :disabled="busy" @click="save">Сохранить</button>
      </div>
    </div>
  </Modal>
</template>
