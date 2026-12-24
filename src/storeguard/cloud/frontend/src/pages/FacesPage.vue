<script setup>
import { computed, onMounted, ref } from "vue";
import { RouterLink } from "vue-router";
import { api } from "../api";
import { can, setStatus } from "../store";
import Icon from "../components/Icon.vue";

const data = ref(null);
const faces = ref(null); // { enabled, state }
const editing = ref(null); // id of the entry whose note is being edited
const note = ref("");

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

onMounted(load);
</script>

<template>
  <div class="page-head">
    <div style="display: flex; flex-direction: column; gap: 2px">
      <h1>Лица</h1>
      <span class="sub" v-if="data">В стоп-листе: {{ data.total }}</span>
    </div>
  </div>

  <div v-if="stateText" class="card" style="flex-direction: row; align-items: center; gap: 12px; border-color: var(--warn)">
    <Icon name="face" :size="22" style="color: var(--warn); flex: none" />
    <span style="font-size: 14px">{{ stateText }}</span>
  </div>

  <div class="card">
    <div style="display: flex; flex-direction: column; gap: 2px">
      <strong style="font-size: 17px">Стоп-лист</strong>
      <span class="muted" style="font-size: 14px">Камеры узнают этих людей по лицу и сразу присылают в Telegram «Человек из стоп-листа» с фото.
        Чтобы добавить человека, откройте инцидент с его лицом и нажмите «Добавить в стоп-лист».</span>
    </div>
    <div v-if="data && data.items.length" style="display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px">
      <div v-for="s in data.items" :key="s.id" style="padding: 14px; border-radius: 12px; background: var(--bg-sunk); border: 1px solid var(--line); display: flex; gap: 14px">
        <div style="width: 96px; height: 120px; flex: none; border-radius: 10px; background: var(--bg-active); overflow: hidden; display: flex; align-items: center; justify-content: center">
          <img v-if="s.has_photo" :src="`/api/stoplist/${s.id}/photo.jpg`" alt="" style="width: 100%; height: 100%; object-fit: cover" />
          <Icon v-else name="person" :size="34" style="color: var(--faint)" />
        </div>
        <div style="flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; font-size: 13px">
          <form v-if="editing === s.id" style="display: flex; flex-direction: column; gap: 6px" @submit.prevent="saveNote(s)">
            <input v-model.trim="note" class="input sm" maxlength="200" placeholder="Например: кофе, 12 декабря" />
            <div style="display: flex; gap: 6px">
              <button class="btn sm primary" type="submit">Сохранить</button>
              <button class="btn sm" type="button" @click="editing = null">Отмена</button>
            </div>
          </form>
          <strong v-else style="font-size: 15px; overflow-wrap: anywhere">{{ s.note || "Без описания" }}</strong>
          <span class="muted">Добавлен {{ when(s.created_at) }}<template v-if="s.created_by"> · {{ s.created_by }}</template></span>
          <RouterLink v-if="s.source_event_id" :to="{ path: '/incidents', query: { id: s.source_event_id } }" style="color: var(--accent)">Инцидент #{{ s.source_num }}</RouterLink>
          <span :style="{ color: s.seen_count ? 'var(--alert)' : 'var(--muted)' }">
            {{ s.seen_count ? `Замечен снова: ${times(s.seen_count)}, последний — ${when(s.last_seen)}` : "Больше не появлялся" }}</span>
          <div v-if="can('resolve') && editing !== s.id" style="display: flex; gap: 6px; margin-top: auto">
            <button class="btn sm" type="button" @click="startEdit(s)">Изменить</button>
            <button class="btn sm danger-ghost" type="button" @click="remove(s)">Убрать</button>
          </div>
        </div>
      </div>
    </div>
    <div v-else-if="data" class="hint">Стоп-лист пуст. Откройте инцидент кражи с лицом человека и нажмите «Добавить в стоп-лист».</div>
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
