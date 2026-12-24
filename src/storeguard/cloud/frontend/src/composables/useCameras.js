// The store's cameras, kept for the whole visit to the panel: going back to
// «Камеры онлайн» shows them at once while a fresh list loads (over a slow
// link that took seconds of «Камер пока нет»). Switching store or logging
// out reloads the page, which clears this.
import { ref } from "vue";

const cameras = ref([]);
const loaded = ref(false); // the list has been fetched at least once

export function useCameras() {
  return { cameras, loaded };
}
