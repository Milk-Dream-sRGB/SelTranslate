import React, { useEffect, useMemo } from "react";
import { useTranslation } from "react-i18next";
import { commands } from "@/bindings";
import { Dropdown, type DropdownOption } from "@/components/ui/Dropdown";
import { LanguageDetectorDownload } from "@/components/settings/LanguageDetectorDownload";
import { useLanguageDetector } from "@/hooks/useLanguageDetector";
import { getTranslatedModelName } from "@/lib/utils/modelTranslation";
import { useModelStore } from "@/stores/modelStore";
import { useFileTranscriptionStore } from "./fileTranscriptionStore";

/** Compact bar above History entries for choosing the file transcription model
 * (remembered across a batch of files) and toggling Auto-select by language. */
export const FileTranscriptionBar: React.FC = () => {
  const { t } = useTranslation();
  const { settings, load, update } = useFileTranscriptionStore();
  const { models, currentModel } = useModelStore();
  const detector = useLanguageDetector();

  useEffect(() => {
    if (settings === null) {
      void load();
    }
  }, [settings, load]);

  const downloadedModels = useMemo(
    () => models.filter((m) => m.is_downloaded),
    [models],
  );

  const defaultModelName = useMemo(() => {
    const targetId = settings?.default_model || currentModel;
    const match = downloadedModels.find((m) => m.id === targetId);
    if (match) return getTranslatedModelName(match, t);
    return t("fileTranscription.bar.dictationModel");
  }, [settings?.default_model, currentModel, downloadedModels, t]);

  const autoSelect = settings?.auto_select_by_language ?? false;
  const missingDetector = detector.downloaded === false;
  const autoChecked =
    (autoSelect && !missingDetector) ||
    (missingDetector && detector.downloading);

  const hasOverrides = useMemo(() => {
    const map = settings?.language_overrides;
    if (!map) return false;
    return Object.values(map).some(
      (modelId) => typeof modelId === "string" && modelId.trim().length > 0,
    );
  }, [settings?.language_overrides]);

  const selectedModelValue = useMemo(() => {
    if (autoChecked) return "";
    const last = settings?.last_selected_model ?? "";
    if (last && downloadedModels.some((m) => m.id === last)) {
      return last;
    }
    return "";
  }, [autoChecked, settings?.last_selected_model, downloadedModels]);

  const modelOptions: DropdownOption[] = useMemo(() => {
    const defaultLabel = autoChecked
      ? t("fileTranscription.bar.autoByLanguage")
      : t("fileTranscription.bar.defaultOption", { model: defaultModelName });
    return [
      { value: "", label: defaultLabel },
      ...downloadedModels.map((model) => ({
        value: model.id,
        label: getTranslatedModelName(model, t),
      })),
    ];
  }, [autoChecked, defaultModelName, downloadedModels, t]);

  const handleModelSelect = (value: string) => {
    if (value === "") {
      void update({ last_selected_model: "" });
    } else {
      void update({
        last_selected_model: value,
        auto_select_by_language: false,
      });
    }
  };

  const handleAutoToggle = async (
    event: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const on = event.target.checked;
    if (!on && detector.downloading) {
      detector.cancel();
    }
    if (on) {
      if (missingDetector) {
        await detector.download();
        const ready = await commands.isLanguageDetectorDownloaded();
        if (!ready) return;
      }
      await update({
        auto_select_by_language: true,
        last_selected_model: "",
      });
    } else {
      await update({ auto_select_by_language: false });
    }
  };

  return (
    <div className="bg-background border border-line rounded-lg px-3 py-2 flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0 flex-1">
          <span className="text-xs font-medium text-ink-3 shrink-0">
            {t("fileTranscription.bar.modelLabel")}
          </span>
          <Dropdown
            options={modelOptions}
            selectedValue={selectedModelValue}
            onSelect={handleModelSelect}
            placeholder={t("fileTranscription.bar.selectModel")}
            className="min-w-[200px] max-w-[320px] flex-1"
            tone="neutral"
          />
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {missingDetector && (
            <LanguageDetectorDownload
              downloading={detector.downloading}
              percent={detector.percent}
              hint={t(
                detector.downloading
                  ? "settings.advanced.languageDetection.downloadingHint"
                  : "settings.advanced.languageDetection.downloadHint",
              )}
              onCancel={detector.cancel}
            />
          )}
          <label className="flex items-center gap-2 text-xs font-medium text-text cursor-pointer select-none">
            <input
              type="checkbox"
              checked={autoChecked}
              onChange={(e) => void handleAutoToggle(e)}
              className="accent-logo-primary cursor-pointer"
            />
            <span>{t("fileTranscription.bar.autoSelectByLanguage")}</span>
          </label>
        </div>
      </div>

      {autoChecked && !hasOverrides && (
        <p className="text-xs text-ink-3">
          {t("fileTranscription.bar.noOverridesHint")}
        </p>
      )}
    </div>
  );
};
