import { create } from "zustand";
import { commands, type FileTranscriptionSettings } from "@/bindings";
import i18n from "@/i18n";
import { notify } from "@/stores/noticeStore";

const DEFAULT_SETTINGS: FileTranscriptionSettings = {
  default_model: "",
  language_overrides: {},
  last_selected_model: "",
  auto_select_by_language: false,
};

interface FileTranscriptionStore {
  settings: FileTranscriptionSettings | null;
  loading: boolean;
  saving: boolean;
  load: () => Promise<void>;
  update: (patch: Partial<FileTranscriptionSettings>) => Promise<void>;
}

export const useFileTranscriptionStore = create<FileTranscriptionStore>()(
  (set, get) => ({
    settings: null,
    loading: false,
    saving: false,

    load: async () => {
      if (get().loading) return;
      set({ loading: true });
      try {
        const settings = await commands.getFileTranscriptionSettings();
        set({ settings });
      } catch (error) {
        console.error("Failed to load file transcription settings:", error);
      } finally {
        set({ loading: false });
      }
    },

    update: async (patch) => {
      const prev = get().settings ?? DEFAULT_SETTINGS;
      const next: FileTranscriptionSettings = { ...prev, ...patch };
      set({ settings: next, saving: true });
      try {
        const result = await commands.setFileTranscriptionSettings(next);
        if (result.status === "ok") {
          set({ settings: result.data });
        } else {
          console.error(
            "Failed to save file transcription settings:",
            result.error,
          );
          set({ settings: prev });
          notify({ title: i18n.t("fileTranscription.saveError") });
        }
      } catch (error) {
        console.error("Failed to save file transcription settings:", error);
        set({ settings: prev });
        notify({ title: i18n.t("fileTranscription.saveError") });
      } finally {
        set({ saving: false });
      }
    },
  }),
);
