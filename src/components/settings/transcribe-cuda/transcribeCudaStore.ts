// SelTranslate: state of the transcription CUDA acceleration card. The
// download/install runs in Rust so progress survives switching sidebar tabs.
import { create } from "zustand";
import { listen } from "@tauri-apps/api/event";
import {
  commands,
  type TranscribeCudaDone,
  type TranscribeCudaErrorEvent,
  type TranscribeCudaPlan,
  type TranscribeCudaProgress,
  type TranscribeCudaStateView,
} from "@/bindings";

interface TranscribeCudaStoreState {
  plan: TranscribeCudaPlan | null;
  view: TranscribeCudaStateView;
  lastDevices: string[];
  actionError: string | null;
  busy: boolean;
  /** Incremented after backend-changing actions so AccelerationSelector refreshes. */
  revision: number;
  init: () => void;
  refresh: () => Promise<void>;
  install: () => Promise<void>;
  cancel: () => Promise<void>;
  discard: () => Promise<void>;
  setEnabled: (enabled: boolean) => Promise<void>;
  uninstall: () => Promise<void>;
  dismissError: () => Promise<void>;
  dismissSuccess: () => void;
}

let listening = false;

export const useTranscribeCudaStore = create<TranscribeCudaStoreState>()(
  (set, get) => ({
    plan: null,
    view: { state: "idle" },
    lastDevices: [],
    actionError: null,
    busy: false,
    revision: 0,

    init: () => {
      if (listening) {
        void get().refresh();
        return;
      }
      listening = true;
      void listen<TranscribeCudaProgress>(
        "transcribe-cuda-progress",
        (event) => {
          set({ view: { state: "running", progress: event.payload } });
        },
      );
      void listen<TranscribeCudaDone>("transcribe-cuda-done", (event) => {
        set((state) => ({
          view: { state: "idle" },
          lastDevices: event.payload.cuda_devices,
          actionError: null,
          revision: state.revision + 1,
        }));
        void get().refresh();
      });
      void listen<TranscribeCudaErrorEvent>(
        "transcribe-cuda-error",
        (event) => {
          set({
            view: {
              state: "error",
              item: event.payload.item,
              kind: event.payload.kind,
              message: event.payload.message,
            },
          });
          void get().refresh();
        },
      );
      void listen("transcribe-cuda-cancelled", () => {
        set({ view: { state: "idle" } });
        void get().refresh();
      });
      void get().refresh();
    },

    refresh: async () => {
      const result = await commands.transcribeCudaPlan();
      if (result.status === "ok") {
        set({ plan: result.data, view: result.data.state });
      }
    },

    install: async () => {
      set({ actionError: null, lastDevices: [] });
      const result = await commands.transcribeCudaInstall();
      if (result.status !== "ok") {
        set({ actionError: result.error });
      }
    },

    cancel: async () => {
      await commands.transcribeCudaCancel();
    },

    discard: async () => {
      set({ busy: true, actionError: null });
      const result = await commands.transcribeCudaDiscard();
      if (result.status !== "ok") {
        set({ actionError: result.error });
      }
      await get().refresh();
      set({ busy: false });
    },

    setEnabled: async (enabled: boolean) => {
      set({ busy: true, actionError: null });
      const result = await commands.transcribeCudaSetEnabled(enabled);
      if (result.status === "ok") {
        set((state) => ({ revision: state.revision + 1 }));
      } else {
        set({ actionError: result.error });
      }
      await get().refresh();
      set({ busy: false });
    },

    uninstall: async () => {
      set({ busy: true, actionError: null, lastDevices: [] });
      const result = await commands.transcribeCudaUninstall();
      if (result.status === "ok") {
        set((state) => ({ revision: state.revision + 1 }));
      } else {
        set({ actionError: result.error });
      }
      await get().refresh();
      set({ busy: false });
    },

    dismissError: async () => {
      set({ actionError: null });
      await commands.transcribeCudaDismissError();
      await get().refresh();
    },

    dismissSuccess: () => set({ lastDevices: [] }),
  }),
);
