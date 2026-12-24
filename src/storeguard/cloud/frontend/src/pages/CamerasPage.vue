<script setup>
import { computed, onMounted, onUnmounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import { api } from "../api";
import { can, clock, setStatus } from "../store";
import { useLive } from "../composables/useLive";
import { useCameras } from "../composables/useCameras";
import Icon from "../components/Icon.vue";
import LiveTile from "../components/LiveTile.vue";
import CameraFormModal from "../components/CameraFormModal.vue";
import CameraDefaults from "../components/CameraDefaults.vue";

const route = useRoute();
const router = useRouter();
const setup = computed(() => route.query.setup === "2");
const live = useLive({ autostart: true });
const { cameras, loaded: camerasLoaded } = useCameras();
const selected = ref(route.query.cam || null);
const showAi = ref(true);
const now = ref(clock());
const editing = ref(null); // camera object | "new" | null
const restarting = ref(false);
const viewer = ref(null);
let timer = null;

async function loadCameras() {
  try {
    cameras.value = (await api("/api/cameras")).cameras || [];
    camerasLoaded.value = true;
  } catch (err) {
    setStatus(err.message, true);
  }
}

// Every camera of the store, with its live session (if detection runs).
const cams = computed(() =>
  cameras.value.map((c, i) => {
    const s = live.sessions.value.find((x) => x.camera_id === c.id);
    const frame = s ? live.frames[s.id] : null;
    const online = Boolean(s && !s.error && frame);
    return {
      ...c, code: `CAM ${String(i + 1).padStart(2, "0")}`, session: s, frame, online,
      rec: Boolean(frame?.meta.rec),
    };
  })
);
const sel = computed(() => cams.value.find((c) => c.id === selected.value) || cams.value[0] || null);
// Only the camera in the big player needs every frame; the rest are tiles.
watch(() => sel.value?.session?.id || null, (id) => live.setFocus(id), { immediate: true });
const onlineCount = computed(() => cams.value.filter((c) => c.online).length);
const counts = computed(() => sel.value?.frame?.meta.counts || { all: 0, staff: 0, visitors: 0 });
const statusLine = computed(() => {
  if (live.state.value === "unavailable") return "детекция не запущена на этом компьютере";
  return `${onlineCount.value} из ${cams.value.length} камер в сети · ИИ анализирует в магазине`;
});

async function restart() {
  restarting.value = true;
  try {
    await live.start();
    setStatus("Камеры перезапущены");
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    restarting.value = false;
  }
}

async function onSaved() {
  editing.value = null;
  await loadCameras();
  // Nothing to restart once no camera is enabled (the server would 400).
  if (live.state.value !== "unavailable" && cameras.value.some((c) => c.enabled)) restart();
}

function fullscreen() {
  viewer.value?.requestFullscreen?.();
}

// ---- zoom in the big player: + / −, Ctrl + wheel (or a touchpad pinch),
// any wheel in full screen, drag to move, double-click to zoom / reset.
const ZOOM_STEPS = [1, 1.5, 2, 3, 4, 6];
const ZOOM_MAX = ZOOM_STEPS[ZOOM_STEPS.length - 1];
const stage = ref(null);
const zoom = ref(1);
const pan = ref({ x: 0, y: 0 }); // px, from the centred position
const dragging = ref(false);
let drag = null;
const zoomLabel = computed(() => `${zoom.value.toLocaleString("ru-RU", { maximumFractionDigits: 1 })}×`);
const zoomStyle = computed(() => ({ transform: `translate(${pan.value.x}px, ${pan.value.y}px) scale(${zoom.value})` }));

// Keep the zoomed picture covering its own frame: no empty gap at an edge.
function clampPan(x, y, z) {
  const el = stage.value;
  if (!el || z <= 1) return { x: 0, y: 0 };
  const mx = ((z - 1) * el.offsetWidth) / 2;
  const my = ((z - 1) * el.offsetHeight) / 2;
  return { x: Math.min(mx, Math.max(-mx, x)), y: Math.min(my, Math.max(-my, y)) };
}

// Zoom to z; the spot at (cx, cy) - px from the picture's centre - stays put.
function zoomTo(z, cx = 0, cy = 0) {
  const next = Math.min(ZOOM_MAX, Math.max(1, z));
  const k = next / zoom.value;
  pan.value = clampPan(cx - (cx - pan.value.x) * k, cy - (cy - pan.value.y) * k, next);
  zoom.value = next;
}

function zoomStep(dir) {
  const z = zoom.value;
  const next = dir > 0
    ? ZOOM_STEPS.find((s) => s > z + 0.01) ?? ZOOM_MAX
    : [...ZOOM_STEPS].reverse().find((s) => s < z - 0.01) ?? 1;
  zoomTo(next);
}

function resetZoom() {
  zoom.value = 1;
  pan.value = { x: 0, y: 0 };
}

function fromCentre(e) {
  const r = stage.value.getBoundingClientRect();
  return [e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height / 2)];
}

function onWheel(e) {
  if (!stage.value) return;
  // On the page a plain wheel scrolls it; in full screen there's nothing to scroll.
  if (!e.ctrlKey && document.fullscreenElement !== viewer.value) return;
  e.preventDefault();
  zoomTo(zoom.value * Math.exp(-e.deltaY * 0.004), ...fromCentre(e));
}

function onDblClick(e) {
  if (!stage.value || e.target.closest("button, a")) return;
  if (zoom.value > 1) resetZoom();
  else zoomTo(2, ...fromCentre(e));
}

function onPointerDown(e) {
  if (zoom.value <= 1 || e.button !== 0 || e.target.closest("button, a")) return;
  drag = { id: e.pointerId, x: e.clientX, y: e.clientY, px: pan.value.x, py: pan.value.y };
  dragging.value = true;
  viewer.value.setPointerCapture(e.pointerId);
}

function onPointerMove(e) {
  if (!drag || e.pointerId !== drag.id) return;
  pan.value = clampPan(drag.px + e.clientX - drag.x, drag.py + e.clientY - drag.y, zoom.value);
}

function onPointerUp(e) {
  if (drag && e.pointerId === drag.id) {
    drag = null;
    dragging.value = false;
  }
}

// Full screen / a resized window changes the picture's size.
function reclamp() {
  pan.value = clampPan(pan.value.x, pan.value.y, zoom.value);
}

// Another camera starts unzoomed; while zoomed, the server sends the camera
// at its own resolution instead of the 960 px live picture.
watch(() => sel.value?.id, resetZoom);
watch(() => zoom.value > 1, (on) => live.setHires(on));

function feedTime(ts) {
  return clock(new Date(ts * 1000));
}

onMounted(async () => {
  timer = setInterval(() => { now.value = clock(); }, 1000);
  document.addEventListener("fullscreenchange", reclamp);
  window.addEventListener("resize", reclamp);
  // Both at once: the cameras and their last pictures are already on screen
  // from the last visit; neither waits for the other over a slow link.
  live.init();
  await loadCameras();
});
onUnmounted(() => {
  clearInterval(timer);
  document.removeEventListener("fullscreenchange", reclamp);
  window.removeEventListener("resize", reclamp);
});
</script>

<template>
  <div v-if="setup" class="card" style="flex-direction: row; align-items: center; justify-content: space-between; flex-wrap: wrap; border-color: #3d4f2a">
    <div style="display: flex; flex-direction: column; gap: 2px">
      <span class="section-label">ШАГ 2 ИЗ 3</span>
      <strong style="font-size: 17px">Подключите IP-камеры магазина</strong>
      <span class="muted" style="font-size: 14px">Укажите IP-адрес — логин и пароль камер задаются один раз ниже, в «Доступ к камерам».</span>
    </div>
    <div class="actions">
      <button class="btn primary" type="button" @click="editing = 'new'">+ Добавить камеру</button>
      <button class="btn" type="button" @click="router.push('/settings?setup=3')">Далее — Telegram-бот</button>
    </div>
  </div>

  <div class="page-head">
    <div style="display: flex; flex-direction: column; gap: 2px">
      <h1>Камеры онлайн <span class="live-badge"><span class="dot blink" style="background: var(--alert); width: 7px; height: 7px"></span>LIVE</span></h1>
      <span class="sub mono">{{ now }} · {{ statusLine }}</span>
    </div>
    <div class="actions">
      <button class="btn" type="button" :style="showAi ? { background: 'var(--bg-accent-soft)', color: 'var(--accent)', fontWeight: 700 } : {}"
              @click="showAi = !showAi">Разметка ИИ: {{ showAi ? "вкл" : "выкл" }}</button>
      <button v-if="can('cams_edit')" class="btn" type="button" @click="editing = 'new'">+ Добавить камеру</button>
    </div>
  </div>

  <div v-if="camerasLoaded && !cameras.length" class="card empty">
    Камер пока нет. <a v-if="can('cams_edit')" href="#" @click.prevent="editing = 'new'">Добавьте первую камеру</a>
  </div>

  <div v-else class="row" style="gap: 20px; align-items: flex-start">
    <div style="flex: 3 1 560px; min-width: 0; display: flex; flex-direction: column; gap: 14px">
      <div ref="viewer" class="video staged" style="height: 480px"
           :style="{ cursor: zoom > 1 ? (dragging ? 'grabbing' : 'grab') : 'default', touchAction: zoom > 1 ? 'none' : 'auto' }"
           @wheel="onWheel" @dblclick="onDblClick" @pointerdown="onPointerDown" @pointermove="onPointerMove"
           @pointerup="onPointerUp" @pointercancel="onPointerUp">
        <div v-if="sel?.frame" ref="stage" class="stage" :style="{ '--ar': sel.frame.meta.ar || 16 / 9 }">
          <div class="zoomer" :style="zoomStyle">
            <img class="frame" :src="sel.frame.url" alt="Видео с камеры" draggable="false"
                 :style="{ opacity: sel.frame.stale ? 0.5 : 1 }" />
            <template v-if="showAi">
              <!-- Thin lines and small labels at any zoom. -->
              <div v-for="p in sel.frame.meta.people" :key="p.id" class="box"
                   :style="{ left: p.box[0] * 100 + '%', top: p.box[1] * 100 + '%', width: p.box[2] * 100 + '%', height: p.box[3] * 100 + '%', borderColor: p.color, borderWidth: 2 / zoom + 'px' }">
                <span class="tag" :style="{ background: p.color, transform: `scale(${1 / zoom})`, transformOrigin: 'left bottom' }">{{ p.label }}</span>
              </div>
            </template>
          </div>
        </div>
        <div v-if="sel && !sel.online" style="position: absolute; inset: 0; background: #0f0f0d; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 12px; text-align: center; padding: 16px" class="text-2">
          <Icon name="nosignal" :size="40" style="color: var(--alert)" />
          <span v-if="live.state.value === 'unavailable'">Детекция не запущена. Запустите <span class="mono">make serve</span> на ПК магазина.</span>
          <span v-else-if="sel.session?.error && /^(no video|could not open)/.test(sel.session.error)">Нет сигнала. Проверьте питание и сеть камеры — причина появится через несколько секунд.</span>
          <span v-else-if="sel.session?.error" style="max-width: 560px">Нет сигнала: {{ sel.session.error }}</span>
          <span v-else-if="!sel.session && sel.enabled">Камера не подключена к детекции.</span>
          <span v-else-if="!sel.enabled">Камера выключена в настройках.</span>
          <span v-else>Подключаемся…</span>
          <button v-if="can('live') && live.state.value !== 'unavailable'" class="btn sm" type="button" :disabled="restarting" @click="restart">Перезапустить камеры</button>
        </div>
        <div class="bar-top"><span>{{ sel?.code }} · {{ sel?.name }}</span><span>{{ now }}</span></div>
        <div v-if="sel?.online" class="zoom-ctl">
          <button type="button" title="Отдалить" :disabled="zoom <= 1" @click="zoomStep(-1)">−</button>
          <button type="button" class="lvl" title="Сбросить масштаб" :disabled="zoom <= 1" @click="resetZoom">{{ zoomLabel }}</button>
          <button type="button" title="Приблизить. Ещё: Ctrl + колесо мыши, двойной щелчок; приближенную картинку можно двигать мышью"
                  :disabled="zoom >= ZOOM_MAX" @click="zoomStep(1)">+</button>
        </div>
        <div v-if="sel?.frame?.stale" class="mono"
             title="Последний кадр с прошлого просмотра; живое видео подключается"
             style="position: absolute; left: 16px; top: 44px; padding: 4px 10px; border-radius: 6px; background: rgba(15, 15, 13, 0.78); color: var(--text-2); font-size: 12px">
          Обновляется…</div>
        <div v-else-if="sel?.online && sel.frame.meta.light" class="mono"
             title="Связь с магазином медленная: картинка меньше и реже, зато без задержки. Полное качество вернётся само, когда связь позволит."
             style="position: absolute; left: 16px; top: 44px; padding: 4px 10px; border-radius: 6px; background: rgba(15, 15, 13, 0.78); color: var(--warn); font-size: 12px">
          Медленная связь · облегчённое видео</div>
        <div v-if="sel?.rec" style="position: absolute; left: 16px; bottom: 16px; display: flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 8px; background: var(--alert); color: var(--bg); font-weight: 700; font-size: 13px">
          <span class="dot blink" style="background: var(--bg)"></span>Идёт запись клипа → Telegram</div>
      </div>

      <div class="card-head" style="gap: 12px">
        <div style="display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px" class="text-2">
          <span style="display: flex; align-items: center; gap: 6px"><span style="width: 12px; height: 12px; border-radius: 3px; border: 2px solid var(--accent)"></span>Сотрудник</span>
          <span style="display: flex; align-items: center; gap: 6px" title="Кто стоит в зоне «Место кассира»"><span style="width: 12px; height: 12px; border-radius: 3px; border: 2px solid #C792FF"></span>Кассир</span>
          <span style="display: flex; align-items: center; gap: 6px"><span style="width: 12px; height: 12px; border-radius: 3px; border: 2px solid var(--visitor)"></span>Посетитель</span>
          <span style="display: flex; align-items: center; gap: 6px"><span style="width: 12px; height: 12px; border-radius: 3px; border: 2px solid var(--warn)"></span>Таймер &lt; 5 мин</span>
          <span style="display: flex; align-items: center; gap: 6px"><span style="width: 12px; height: 12px; border-radius: 3px; border: 2px solid var(--alert)"></span>Нарушение — запись</span>
        </div>
        <div class="actions">
          <a class="btn sm" :class="{ disabled: !sel?.online }" :href="sel?.online ? `/live/api/session/${sel.session.id}/clip.mp4` : undefined" download>Записать клип</a>
          <a class="btn sm" :class="{ disabled: !sel?.online }" :href="sel?.online ? `/live/api/session/${sel.session.id}/snapshot.jpg` : undefined" download>Снимок</a>
          <button class="btn sm" type="button" @click="fullscreen">На весь экран</button>
        </div>
      </div>

      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px">
        <button v-for="c in cams" :key="c.id" type="button" @click="selected = c.id"
                :style="{ padding: 0, textAlign: 'left', borderRadius: '12px', overflow: 'hidden', background: 'var(--bg-card)', color: 'var(--text)', cursor: 'pointer', border: `2px solid ${sel?.id === c.id ? 'var(--accent)' : 'var(--line)'}` }">
          <LiveTile :frame="c.frame" :online="c.online" :boxes="showAi" height="96px" style="border: none; border-radius: 0" />
          <div style="padding: 8px 10px; display: flex; justify-content: space-between; align-items: center; gap: 6px">
            <span style="font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis">{{ c.name }}</span>
            <span class="dot" :style="{ background: c.online ? (c.rec ? 'var(--alert)' : 'var(--accent)') : 'var(--faint)' }"></span>
          </div>
        </button>
      </div>
    </div>

    <div style="flex: 1 1 300px; min-width: 0; display: flex; flex-direction: column; gap: 14px">
      <div class="card" style="padding: 20px; gap: 12px">
        <strong>Сейчас в кадре</strong>
        <div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; text-align: center">
          <div style="padding: 10px 4px; border-radius: 10px; background: var(--bg-sunk); display: flex; flex-direction: column"><strong style="font-size: 24px">{{ counts.all }}</strong><span class="muted" style="font-size: 12px">людей</span></div>
          <div style="padding: 10px 4px; border-radius: 10px; background: var(--bg-sunk); display: flex; flex-direction: column"><strong style="font-size: 24px; color: var(--accent)">{{ counts.staff }}</strong><span class="muted" style="font-size: 12px">сотрудн.</span></div>
          <div style="padding: 10px 4px; border-radius: 10px; background: var(--bg-sunk); display: flex; flex-direction: column"><strong style="font-size: 24px; color: var(--visitor)">{{ counts.visitors }}</strong><span class="muted" style="font-size: 12px">посетит.</span></div>
        </div>
      </div>
      <div class="card" style="padding: 20px; gap: 4px">
        <div class="card-head" style="margin-bottom: 8px"><strong>События в реальном времени</strong>
          <router-link v-if="can('archive')" to="/incidents" style="font-size: 13px">Все</router-link></div>
        <div v-for="(e, i) in live.feed.value.slice(0, 5)" :key="e.seq" style="display: flex; gap: 10px; padding: 10px; border-radius: 10px; align-items: flex-start"
             :style="{ background: i === 0 ? 'var(--bg-accent-soft)' : 'transparent' }">
          <span class="dot" :style="{ background: e.color, marginTop: '7px' }"></span>
          <div style="flex: 1; min-width: 0; display: flex; flex-direction: column; line-height: 1.35">
            <span style="font-size: 14px; font-weight: 600">{{ e.title }}</span>
            <span class="muted mono" style="font-size: 12px">{{ feedTime(e.ts) }} · {{ e.cam }}</span>
          </div>
        </div>
        <div v-if="!live.feed.value.length" class="empty" style="padding: 16px 0">Пока тихо — события появятся здесь</div>
      </div>
    </div>
  </div>

  <template v-if="can('cams_edit') && cameras.length">
    <div class="card flush">
      <div class="card-head" style="padding: 16px 20px; border-bottom: 1px solid var(--line)">
        <strong class="card-title">Настройка камер</strong>
        <button class="btn sm" type="button" :disabled="restarting || live.state.value === 'unavailable'" @click="restart">Перезапустить детекцию</button>
      </div>
      <div class="table">
        <div style="min-width: 720px">
          <div class="thead" style="grid-template-columns: 1.5fr 1.5fr 1.1fr 0.6fr 1fr 0.9fr">
            <span>КАМЕРА</span><span>ПОТОК</span><span>АНАЛИЗ</span><span>ЗОНЫ</span><span>СТАТУС</span><span></span></div>
          <div v-for="c in cams" :key="c.id" class="tr" style="grid-template-columns: 1.5fr 1.5fr 1.1fr 0.6fr 1fr 0.9fr">
            <span><strong>{{ c.name }}</strong> <span class="muted mono" style="font-size: 12px">{{ c.code }}</span></span>
            <span class="muted mono" style="font-size: 12px; overflow: hidden; text-overflow: ellipsis">{{ { hikvision: "Hikvision", onvif: "ONVIF", rtsp: "RTSP" }[c.kind] || "RTSP" }} · {{ c.label }}{{ c.username ? " · свой логин" : "" }}</span>
            <span class="mono" style="font-size: 12px" :title="c.stream === 'sub' ? 'Дополнительный поток: легче для ПК, без распознавания лиц' : 'Основной поток: полное разрешение'">
              {{ c.stream === "sub" ? "доп." : "основной" }} · {{ c.analysis_fps || 12 }} к/с</span>
            <span class="mono">{{ c.zones.length }}</span>
            <span :style="{ color: !c.enabled ? 'var(--muted)' : c.online ? 'var(--accent)' : 'var(--alert)' }">{{ !c.enabled ? "выключена" : c.online ? "в сети" : "нет сигнала" }}</span>
            <span style="justify-self: end"><button class="btn sm" type="button" @click="editing = c">Изменить</button></span>
          </div>
        </div>
      </div>
    </div>
    <CameraDefaults />
  </template>
  <CameraDefaults v-else-if="can('cams_edit') && setup" />

  <CameraFormModal v-if="editing" :camera="editing === 'new' ? null : editing"
                   :session-id="editing !== 'new' && editing ? cams.find((c) => c.id === editing.id)?.session?.id : null"
                   @close="editing = null" @saved="onSaved" />
</template>
