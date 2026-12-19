import { create } from "zustand";
import { commands, type VisionSettings } from "@/bindings";
import i18n from "@/i18n";
import { notify } from "@/stores/noticeStore";

export const DEFAULT_VISION_SETTINGS: VisionSettings = {
  model_path: "",
  mmproj_path: "",
  no_mmproj_offload: false,
  quant_kv_cache: false,
  max_tokens: 1024,
  image_max_tokens: 0,
  parallel_slots: 1,
};

interface VisionStore {
  settings: VisionSettings | null;
  loading: boolean;
  load: () => Promise<void>;
  update: (patch: Partial<VisionSettings>) => Promise<boolean>;
}

export const useVisionStore = create<VisionStore>()((set, get) => ({
  settings: null,
  loading: false,

  load: async () => {
    if (get().loading) return;
    set({ loading: true });
    try {
      const settings = await commands.getVisionSettings();
      set({ settings });
    } catch (error) {
      console.error("Failed to load vision settings:", error);
    } finally {
      set({ loading: false });
    }
  },

  update: async (patch) => {
    const prev = get().settings ?? DEFAULT_VISION_SETTINGS;
    const next: VisionSettings = { ...prev, ...patch };
    set({ settings: next });
    try {
      const result = await commands.setVisionSettings(next);
      if (result.status === "ok") {
        set({ settings: result.data });
        return true;
      }
      console.error("Failed to save vision settings:", result.error);
      set({ settings: prev });
      notify({ title: i18n.t("visionSettings.saveError") });
      return false;
    } catch (error) {
      console.error("Failed to save vision settings:", error);
      set({ settings: prev });
      notify({ title: i18n.t("visionSettings.saveError") });
      return false;
    }
  },
}));
