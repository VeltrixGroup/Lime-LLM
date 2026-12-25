<script setup>
import { computed, onMounted, onUnmounted, ref } from "vue";
import { RouterLink } from "vue-router";
import { api } from "../api";
import { can, setStatus } from "../store";
import Icon from "../components/Icon.vue";

const data = ref(null);
const faces = ref(null); // { enabled, state }
const editing = ref(null); // id of the entry whose note is being edited
const note = ref("");

// «Замеченные лица»: faces from theft incidents, filled in by the cameras.
const seen = ref(null);
const days = ref(7);
const acting = ref(null); // { id, mode: "stop" | "staff" } — the card with an open form
const seenNote = ref("");
const employees = ref([]);
const staffId = ref("");
const REFRESH_MS = 30000;
let timer = null;

// What the face models are doing on the store PC (see storeguard.faces).
const STATE_TEXT = {
  idle: "Модели распознавания лиц ещё не загружены — они загрузятся сами, когда запустятся камеры.",
  loading: "Модели распознавания лиц загружаются (около 260 МБ при первом запуске) — это займёт несколько минут.",
  failed: "Модели распознавания лиц не загрузились — проверьте интернет на ПК магазина и перезапустите программу.",
  off: "Распознавание лиц выключено на этом сервере.",
};
const stateText = computed(() => (faces.value ? STATE_TEXT[faces.value.state] || null : null));

async function load() {
  try {
    [data.value, faces.value] = await Promise.all([api("/api/stoplist"), api("/api/faces/status")]);
  } catch (err) {
    setStatus(err.message, true);
  }
}

async function loadSeen({ quiet = false } = {}) {
  try {
    const want = days.value;
    const out = await api(`/api/faces/seen?days=${want}`);
    if (want === days.value) seen.value = out;
  } catch (err) {
    if (!quiet) setStatus(err.message, true);
  }
}

function pickDays(d) {
  days.value = d;
  loadSeen();
}

async function openStaff(p) {
  try {
    employees.value = (await api("/api/employees")).items;
    if (!employees.value.length) {
      setStatus("Сначала добавьте сотрудника в разделе «Сотрудники»", true);
      return;
    }
    staffId.value = employees.value[0].id;
    acting.value = { id: p.id, mode: "staff" };
  } catch (err) {
    setStatus(err.message, true);
  }
}

async function addSeenToStoplist(p) {
  try {
    await api("/api/stoplist", { method: "POST", body: { event_id: p.event_id, note: seenNote.value } });
    acting.value = null;
    seenNote.value = "";
    setStatus("Добавлен в стоп-лист — камеры сообщат, если этот человек придёт снова");
    await Promise.all([load(), loadSeen()]);
  } catch (err) {
    setStatus(err.message, true);
  }
}

async function markSeenStaff(p) {
  try {
    await api(`/api/employees/${staffId.value}/faces/from-incident`, { method: "POST", body: { event_id: p.event_id } });
    acting.value = null;
    setStatus("Лицо добавлено сотруднику — камеры будут узнавать его по лицу");
    await loadSeen();
  } catch (err) {
    setStatus(err.message, true);
  }
}

function when(iso) {
  const t = new Date(iso);
  return Number.isNaN(t.getTime()) ? "" : t.toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit" });
}
const times = (n) => `${n} ${n % 10 === 1 && n % 100 !== 11 ? "раз" : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? "раза" : "раз"}`;

function startEdit(s) {
  editing.value = s.id;
  note.value = s.note;
}

async function saveNote(s) {
  try {
    const out = await api(`/api/stoplist/${s.id}`, { method: "PATCH", body: { note: note.value } });
    s.note = out.note;
    editing.value = null;
    setStatus("Сохранено");
  } catch (err) {
    setStatus(err.message, true);
  }
}

async function remove(s) {
  if (!window.confirm("Убрать человека из стоп-листа? Камеры перестанут его узнавать.")) return;
  try {
    await api(`/api/stoplist/${s.id}`, { method: "DELETE" });
    data.value.items = data.value.items.filter((x) => x.id !== s.id);
    data.value.total -= 1;
    setStatus("Убран из стоп-листа");
  } catch (err) {
    setStatus(err.message, true);
  }
}

onMounted(() => {
  load();
  loadSeen();
  // New incidents bring new faces: keep the list current while it's open
  // (not while a form on a card is open, so it doesn't jump under the hand).
  timer = setInterval(() => !acting.value && !editing.value && loadSeen({ quiet: true }), REFRESH_MS);
});
onUnmounted(() => clearInterval(timer));
</script>

<template>
  <div class="page-head">
    <div style="display: flex; flex-direction: column; gap: 2px">
      <h1>Лица</h1>
      <span class="sub" v-if="data">В стоп-листе: {{ data.total }}<template v-if="seen"> · замечено за {{ days === 1 ? "сутки" : `${days} дней` }}: {{ seen.total }}</template></span>
    </div>
  </div>

  <div v-if="stateText" class="card" style="flex-direction: row; align-items: center; gap: 12px; border-color: var(--warn)">
    <Icon name="face" :size="22" style="color: var(--warn); flex: none" />
    <span style="font-size: 14px">{{ stateText }}</span>
  </div>

  <div class="card">
    <div class="card-head" style="align-items: flex-start; gap: 12px; flex-wrap: wrap">
      <div style="display: flex; flex-direction: column; gap: 2px; flex: 1 1 320px">
        <strong style="font-size: 17px">Замеченные лица</strong>
        <span class="muted" style="font-size: 14px">Лица людей из инцидентов краж появляются здесь сами, как только камера их увидит.
          Один человек — одна карточка, даже если он попал в несколько инцидентов. Ложные тревоги и сотрудники сюда не попадают.</span>
      </div>
      <div class="seg">
        <button type="button" :class="{ on: days === 1 }" @click="pickDays(1)">Сутки</button>
        <button type="button" :class="{ on: days === 7 }" @click="pickDays(7)">Неделя</button>
        <button type="button" :class="{ on: days === 30 }" @click="pickDays(30)">Месяц</button>
      </div>
    </div>
    <div v-if="seen && seen.items.length" style="display: grid; grid-template-columns: repeat(auto-fill, minmax(min(320px, 100%), 1fr)); gap: 12px">
      <div v-for="p in seen.items" :key="p.id" style="padding: 14px; border-radius: 12px; background: var(--bg-sunk); border: 1px solid var(--line); display: flex; gap: 14px">
        <div style="width: 96px; height: 120px; flex: none; border-radius: 10px; background: var(--bg-active); overflow: hidden">
          <img :src="`/api/incidents/${p.photo_event_id}/face.jpg`" alt="Лицо" style="width: 100%; height: 100%; object-fit: cover" />
        </div>
        <div style="flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; font-size: 13px">
          <strong style="font-size: 15px" :style="{ color: p.count > 1 ? 'var(--alert)' : 'var(--text)' }">
            {{ p.count > 1 ? `Замечен ${times(p.count)}` : "1 инцидент" }}</strong>
          <span class="muted">{{ p.count > 1 ? `${when(p.first_seen)} — ${when(p.last_seen)}` : when(p.last_seen) }}</span>
          <span v-if="p.cameras.length" class="muted" style="overflow-wrap: anywhere">{{ p.cameras.join(", ") }}</span>
          <span style="display: flex; gap: 8px; flex-wrap: wrap">
            <RouterLink v-for="i in p.incidents" :key="i.id" :to="{ path: '/incidents', query: { id: i.id } }" style="color: var(--accent)">#{{ i.num }}</RouterLink></span>
          <form v-if="acting && acting.id === p.id && acting.mode === 'stop'" style="display: flex; flex-direction: column; gap: 6px" @submit.prevent="addSeenToStoplist(p)">
            <input v-model.trim="seenNote" class="input sm" maxlength="200" placeholder="Что взял, когда (необязательно)" />
            <div style="display: flex; gap: 6px; flex-wrap: wrap">
              <button class="btn sm danger" type="submit">Добавить</button>
              <button class="btn sm" type="button" @click="acting = null">Отмена</button>
            </div>
          </form>
          <form v-else-if="acting && acting.id === p.id && acting.mode === 'staff'" style="display: flex; flex-direction: column; gap: 6px" @submit.prevent="markSeenStaff(p)">
            <select v-model="staffId" class="input sm"><option v-for="e in employees" :key="e.id" :value="e.id">{{ e.name }}</option></select>
            <div style="display: flex; gap: 6px; flex-wrap: wrap">
              <button class="btn sm primary" type="submit">Сохранить</button>
              <button class="btn sm" type="button" @click="acting = null">Отмена</button>
            </div>
          </form>
          <div v-else-if="p.event_id" style="display: flex; gap: 6px; flex-wrap: wrap; margin-top: auto">
            <button v-if="can('resolve')" class="btn sm danger" type="button" @click="acting = { id: p.id, mode: 'stop' }; seenNote = ''">В стоп-лист</button>
            <button v-if="can('staff_tag')" class="btn sm" type="button" @click="openStaff(p)">Это сотрудник</button>
          </div>
          <span v-else class="faint" style="margin-top: auto">Лицо нечёткое — по нему не узнать человека снова</span>
        </div>
      </div>
    </div>
    <div v-else-if="seen" class="hint">Пока никого. Как только камера заметит кражу и увидит лицо человека, его фото появится здесь — страница обновляется сама.</div>
  </div>

  <div class="card">
    <div style="display: flex; flex-direction: column; gap: 2px">
      <strong style="font-size: 17px">Стоп-лист</strong>
      <span class="muted" style="font-size: 14px">Камеры узнают этих людей по лицу и сразу присылают в Telegram «Человек из стоп-листа» с фото.
        Чтобы добавить человека, нажмите «В стоп-лист» на его карточке выше или в инциденте.</span>
    </div>
    <div v-if="data && data.items.length" style="display: grid; grid-template-columns: repeat(auto-fill, minmax(min(320px, 100%), 1fr)); gap: 12px">
      <div v-for="s in data.items" :key="s.id" style="padding: 14px; border-radius: 12px; background: var(--bg-sunk); border: 1px solid var(--line); display: flex; gap: 14px">
        <div style="width: 96px; height: 120px; flex: none; border-radius: 10px; background: var(--bg-active); overflow: hidden; display: flex; align-items: center; justify-content: center">
          <img v-if="s.has_photo" :src="`/api/stoplist/${s.id}/photo.jpg`" alt="" style="width: 100%; height: 100%; object-fit: cover" />
          <Icon v-else name="person" :size="34" style="color: var(--faint)" />
        </div>
        <div style="flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; font-size: 13px">
          <form v-if="editing === s.id" style="display: flex; flex-direction: column; gap: 6px" @submit.prevent="saveNote(s)">
            <input v-model.trim="note" class="input sm" maxlength="200" placeholder="Например: кофе, 12 декабря" />
            <div style="display: flex; gap: 6px; flex-wrap: wrap">
              <button class="btn sm primary" type="submit">Сохранить</button>
              <button class="btn sm" type="button" @click="editing = null">Отмена</button>
            </div>
          </form>
          <strong v-else style="font-size: 15px; overflow-wrap: anywhere">{{ s.note || "Без описания" }}</strong>
          <span class="muted">Добавлен {{ when(s.created_at) }}<template v-if="s.created_by"> · {{ s.created_by }}</template></span>
          <RouterLink v-if="s.source_event_id" :to="{ path: '/incidents', query: { id: s.source_event_id } }" style="color: var(--accent)">Инцидент #{{ s.source_num }}</RouterLink>
          <span :style="{ color: s.seen_count ? 'var(--alert)' : 'var(--muted)' }">
            {{ s.seen_count ? `Замечен снова: ${times(s.seen_count)}, последний — ${when(s.last_seen)}` : "Больше не появлялся" }}</span>
          <div v-if="can('resolve') && editing !== s.id" style="display: flex; gap: 6px; flex-wrap: wrap; margin-top: auto">
            <button class="btn sm" type="button" @click="startEdit(s)">Изменить</button>
            <button class="btn sm danger-ghost" type="button" @click="remove(s)">Убрать</button>
          </div>
        </div>
      </div>
    </div>
    <div v-else-if="data" class="hint">Стоп-лист пуст. Нажмите «В стоп-лист» на карточке в «Замеченных лицах» или в инциденте.</div>
  </div>

  <div class="card">
    <div style="display: flex; flex-direction: column; gap: 2px">
      <strong style="font-size: 17px">Сотрудники по лицу</strong>
      <span class="muted" style="font-size: 14px">Загрузите фото лица сотрудника в разделе
        <RouterLink to="/employees" style="color: var(--accent)">«Сотрудники»</RouterLink> — камеры будут узнавать его по лицу, а не только по одежде.
        Если сотрудник спрячет товар, придёт отдельный инцидент «Сотрудник спрятал товар» с его именем и фото.</span>
    </div>
  </div>
</template>
