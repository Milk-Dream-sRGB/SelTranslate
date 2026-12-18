import React, { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Plus, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { Dropdown, type DropdownOption } from "@/components/ui/Dropdown";
import { SettingContainer } from "@/components/ui/SettingContainer";
import { SettingsGroup } from "@/components/ui/SettingsGroup";
import { LANGUAGES, languageName } from "@/lib/constants/languages";
import { getTranslatedModelName } from "@/lib/utils/modelTranslation";
import { useModelStore } from "@/stores/modelStore";
import { useFileTranscriptionStore } from "./fileTranscriptionStore";

/** Advanced settings group for configuring the default file transcription
 * speech model and optional per-language model overrides. */
export const FileTranscriptionSettings: React.FC = () => {
  const { t, i18n } = useTranslation();
  const { settings, load, update } = useFileTranscriptionStore();
  const { models } = useModelStore();
  const [newLang, setNewLang] = useState("");
  const [newModel, setNewModel] = useState("");

  useEffect(() => {
    if (settings === null) {
      void load();
    }
  }, [settings, load]);

  const downloadedModels = useMemo(
    () => models.filter((m) => m.is_downloaded),
    [models],
  );

  const modelOptions: DropdownOption[] = useMemo(
    () =>
      downloadedModels.map((model) => ({
        value: model.id,
        label: getTranslatedModelName(model, t),
      })),
    [downloadedModels, t],
  );

  const defaultModelOptions: DropdownOption[] = useMemo(() => {
    const saved = settings?.default_model ?? "";
    const options: DropdownOption[] = [
      { value: "", label: t("fileTranscription.settings.followDictation") },
      ...modelOptions,
    ];
    if (saved && !downloadedModels.some((m) => m.id === saved)) {
      options.push({
        value: saved,
        label: t("fileTranscription.settings.missingModel", { id: saved }),
        disabled: true,
      });
    }
    return options;
  }, [settings?.default_model, modelOptions, downloadedModels, t]);

  const overridesList = useMemo(() => {
    const map = settings?.language_overrides ?? {};
    return Object.entries(map)
      .filter(
        (entry): entry is [string, string] =>
          entry[0].length > 0 &&
          typeof entry[1] === "string" &&
          entry[1].length > 0,
      )
      .sort(([a], [b]) =>
        languageName(a, i18n.language).localeCompare(
          languageName(b, i18n.language),
        ),
      );
  }, [settings?.language_overrides, i18n.language]);

  const configuredCodes = useMemo(
    () => new Set(overridesList.map(([code]) => code)),
    [overridesList],
  );

  const availableLanguageOptions: DropdownOption[] = useMemo(
    () =>
      LANGUAGES.filter((l) => !configuredCodes.has(l.code)).map((l) => ({
        value: l.code,
        label: `${languageName(l.code, i18n.language)} · ${l.native}`,
      })),
    [configuredCodes, i18n.language],
  );

  const saveOverrides = (next: Record<string, string>) => {
    void update({ language_overrides: next });
  };

  const handleOverrideModelChange = (code: string, modelId: string) => {
    const next: Record<string, string> = {};
    for (const [k, v] of overridesList) {
      next[k] = k === code ? modelId : v;
    }
    saveOverrides(next);
  };

  const handleRemoveOverride = (code: string) => {
    const next: Record<string, string> = {};
    for (const [k, v] of overridesList) {
      if (k !== code) next[k] = v;
    }
    saveOverrides(next);
  };

  const handleAddOverride = () => {
    if (!newLang || !newModel) return;
    const next: Record<string, string> = {};
    for (const [k, v] of overridesList) {
      next[k] = v;
    }
    next[newLang] = newModel;
    saveOverrides(next);
    setNewLang("");
    setNewModel("");
  };

  const optionsForOverride = (currentModelId: string): DropdownOption[] => {
    if (downloadedModels.some((m) => m.id === currentModelId)) {
      return modelOptions;
    }
    return [
      ...modelOptions,
      {
        value: currentModelId,
        label: t("fileTranscription.settings.missingModel", {
          id: currentModelId,
        }),
        disabled: true,
      },
    ];
  };

  return (
    <SettingsGroup title={t("fileTranscription.settings.title")}>
      <SettingContainer
        title={t("fileTranscription.settings.defaultModelTitle")}
        description={t("fileTranscription.settings.defaultModelDescription")}
        descriptionMode="tooltip"
        grouped={true}
      >
        <Dropdown
          options={defaultModelOptions}
          selectedValue={settings?.default_model ?? ""}
          onSelect={(value) => void update({ default_model: value })}
          placeholder={t("fileTranscription.settings.followDictation")}
          tone="neutral"
        />
      </SettingContainer>

      <SettingContainer
        title={t("fileTranscription.settings.overridesTitle")}
        description={t("fileTranscription.settings.overridesDescription")}
        descriptionMode="tooltip"
        grouped={true}
        layout="stacked"
      >
        <div className="flex flex-col gap-2">
          {overridesList.map(([code, modelId]) => (
            <div key={code} className="flex items-center gap-2">
              <span className="text-sm text-text min-w-[140px] truncate">
                {languageName(code, i18n.language)}
              </span>
              <Dropdown
                options={optionsForOverride(modelId)}
                selectedValue={modelId}
                onSelect={(value) => handleOverrideModelChange(code, value)}
                className="flex-1 min-w-0"
                tone="neutral"
              />
              <button
                type="button"
                onClick={() => handleRemoveOverride(code)}
                className="p-1.5 rounded-md text-ink-3 hover:text-logo-primary cursor-pointer"
                title={t("fileTranscription.settings.removeOverride")}
                aria-label={t("fileTranscription.settings.removeOverride")}
              >
                <Trash2 className="w-4 h-4" />
              </button>
            </div>
          ))}

          {downloadedModels.length === 0 ? (
            <p className="text-xs text-ink-3">
              {t("fileTranscription.settings.noDownloadedModels")}
            </p>
          ) : (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <Dropdown
                options={availableLanguageOptions}
                selectedValue={newLang || null}
                onSelect={setNewLang}
                placeholder={t("fileTranscription.settings.selectLanguage")}
                className="min-w-[180px] flex-1"
                tone="neutral"
              />
              <Dropdown
                options={modelOptions}
                selectedValue={newModel || null}
                onSelect={setNewModel}
                placeholder={t("fileTranscription.settings.selectModel")}
                className="min-w-[200px] flex-1"
                tone="neutral"
              />
              <Button
                variant="secondary"
                size="sm"
                disabled={!newLang || !newModel}
                onClick={handleAddOverride}
                className="flex items-center gap-1 shrink-0"
              >
                <Plus className="w-4 h-4" />
                <span>{t("fileTranscription.settings.addOverride")}</span>
              </Button>
            </div>
          )}
        </div>
      </SettingContainer>
    </SettingsGroup>
  );
};
