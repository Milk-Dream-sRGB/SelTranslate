import React, { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { open } from "@tauri-apps/plugin-dialog";
import { commands } from "@/bindings";
import { Button } from "@/components/ui/Button";
import { Dropdown, type DropdownOption } from "@/components/ui/Dropdown";
import { Input } from "@/components/ui/Input";
import { SettingContainer } from "@/components/ui/SettingContainer";
import { SettingsGroup } from "@/components/ui/SettingsGroup";
import { ToggleSwitch } from "@/components/ui/ToggleSwitch";
import { DEFAULT_VISION_SETTINGS, useVisionStore } from "./visionStore";

const MAX_TOKENS_PRESETS = [512, 1024, 2048, 4096];
const IMAGE_TOKENS_PRESETS = [0, 512, 1024, 2048];
const SLOTS_PRESETS = [1, 2, 4];

/** Settings group for local Vision GGUF models (`--describe-image` CLI). */
export const VisionSettings: React.FC = () => {
  const { t } = useTranslation();
  const { settings, loading, loadError, load, update } = useVisionStore();
  const current = settings ?? DEFAULT_VISION_SETTINGS;

  const [modelDraft, setModelDraft] = useState(current.model_path);
  const [mmprojDraft, setMmprojDraft] = useState(current.mmproj_path);
  const modelCommitGenRef = useRef(0);

  useEffect(() => {
    if (settings === null && !loading && !loadError) {
      void load();
    }
  }, [settings, loading, loadError, load]);

  useEffect(() => {
    setModelDraft(current.model_path);
  }, [current.model_path]);

  useEffect(() => {
    setMmprojDraft(current.mmproj_path);
  }, [current.mmproj_path]);

  const commitModelPath = async (raw: string) => {
    const trimmed = raw.trim();
    if (trimmed === current.model_path) {
      setModelDraft(current.model_path);
      return;
    }
    const gen = ++modelCommitGenRef.current;
    let detectedMmproj: string | null = null;
    if (trimmed) {
      try {
        detectedMmproj = await commands.visionDetectMmproj(trimmed);
      } catch (error) {
        console.error("Failed to detect mmproj:", error);
      }
    }
    if (gen !== modelCommitGenRef.current) {
      return;
    }
    const ok = await update({
      model_path: trimmed,
      mmproj_path: detectedMmproj ?? "",
    });
    if (!ok) {
      const latest = useVisionStore.getState().settings;
      if (latest) {
        setModelDraft(latest.model_path);
        setMmprojDraft(latest.mmproj_path);
      }
    }
  };

  const commitMmprojPath = async (raw: string) => {
    const trimmed = raw.trim();
    if (trimmed === current.mmproj_path) {
      setMmprojDraft(current.mmproj_path);
      return;
    }
    const ok = await update({ mmproj_path: trimmed });
    if (!ok) {
      const latest = useVisionStore.getState().settings;
      if (latest) {
        setMmprojDraft(latest.mmproj_path);
      }
    }
  };

  const browseModel = async () => {
    const picked = await open({
      multiple: false,
      directory: false,
      defaultPath: current.model_path || undefined,
      filters: [{ name: t("visionSettings.ggufFilter"), extensions: ["gguf"] }],
    });
    if (typeof picked === "string") {
      await commitModelPath(picked);
    }
  };

  const browseMmproj = async () => {
    const picked = await open({
      multiple: false,
      directory: false,
      defaultPath: current.mmproj_path || current.model_path || undefined,
      filters: [{ name: t("visionSettings.ggufFilter"), extensions: ["gguf"] }],
    });
    if (typeof picked === "string") {
      await commitMmprojPath(picked);
    }
  };

  const maxTokensOptions: DropdownOption[] = useMemo(() => {
    const values = MAX_TOKENS_PRESETS.includes(current.max_tokens)
      ? MAX_TOKENS_PRESETS
      : [...MAX_TOKENS_PRESETS, current.max_tokens].sort((a, b) => a - b);
    return values.map((n) => ({
      value: String(n),
      label:
        n === 1024
          ? t("visionSettings.maxTokensDefault", { count: n })
          : String(n),
    }));
  }, [current.max_tokens, t]);

  const imageTokensOptions: DropdownOption[] = useMemo(() => {
    const values = IMAGE_TOKENS_PRESETS.includes(current.image_max_tokens)
      ? IMAGE_TOKENS_PRESETS
      : [...IMAGE_TOKENS_PRESETS, current.image_max_tokens].sort(
          (a, b) => a - b,
        );
    return values.map((n) => ({
      value: String(n),
      label:
        n === 0
          ? t("visionSettings.imageMaxTokensAuto")
          : t("visionSettings.imageMaxTokensValue", { count: n }),
    }));
  }, [current.image_max_tokens, t]);

  const slotsOptions: DropdownOption[] = useMemo(() => {
    const values = SLOTS_PRESETS.includes(current.parallel_slots)
      ? SLOTS_PRESETS
      : [...SLOTS_PRESETS, current.parallel_slots].sort((a, b) => a - b);
    return values.map((n) => ({
      value: String(n),
      label: String(n),
    }));
  }, [current.parallel_slots]);

  if (!settings) {
    return null;
  }

  return (
    <SettingsGroup
      title={t("visionSettings.title")}
      description={t("visionSettings.description")}
    >
      <SettingContainer
        title={t("visionSettings.modelPath.title")}
        description={t("visionSettings.modelPath.description")}
        descriptionMode="inline"
        grouped={true}
        layout="stacked"
      >
        <div className="flex items-center gap-2">
          <Input
            type="text"
            variant="compact"
            className="min-w-0 flex-1 font-mono"
            value={modelDraft}
            placeholder={t("visionSettings.modelPath.placeholder")}
            spellCheck={false}
            onChange={(e) => setModelDraft(e.target.value)}
            onBlur={() => void commitModelPath(modelDraft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.currentTarget.blur();
            }}
          />
          <Button variant="secondary" onClick={() => void browseModel()}>
            {t("visionSettings.browse")}
          </Button>
          {current.model_path && (
            <Button
              variant="secondary"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                modelCommitGenRef.current += 1;
                void update({ model_path: "", mmproj_path: "" });
              }}
            >
              {t("visionSettings.clear")}
            </Button>
          )}
        </div>
      </SettingContainer>

      <SettingContainer
        title={t("visionSettings.mmprojPath.title")}
        description={t("visionSettings.mmprojPath.description")}
        descriptionMode="inline"
        grouped={true}
        layout="stacked"
      >
        <div className="flex items-center gap-2">
          <Input
            type="text"
            variant="compact"
            className="min-w-0 flex-1 font-mono"
            value={mmprojDraft}
            placeholder={t("visionSettings.mmprojPath.placeholder")}
            spellCheck={false}
            onChange={(e) => setMmprojDraft(e.target.value)}
            onBlur={() => void commitMmprojPath(mmprojDraft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.currentTarget.blur();
            }}
          />
          <Button variant="secondary" onClick={() => void browseMmproj()}>
            {t("visionSettings.browse")}
          </Button>
          {current.mmproj_path && (
            <Button
              variant="secondary"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void update({ mmproj_path: "" })}
            >
              {t("visionSettings.clear")}
            </Button>
          )}
        </div>
      </SettingContainer>

      <ToggleSwitch
        checked={current.no_mmproj_offload}
        onChange={(checked) => void update({ no_mmproj_offload: checked })}
        label={t("visionSettings.noMmprojOffload.title")}
        description={t("visionSettings.noMmprojOffload.description")}
        descriptionMode="tooltip"
        grouped={true}
      />

      <ToggleSwitch
        checked={current.quant_kv_cache}
        onChange={(checked) => void update({ quant_kv_cache: checked })}
        label={t("visionSettings.quantKvCache.title")}
        description={t("visionSettings.quantKvCache.description")}
        descriptionMode="tooltip"
        grouped={true}
      />

      <SettingContainer
        title={t("visionSettings.maxTokens.title")}
        description={t("visionSettings.maxTokens.description")}
        descriptionMode="tooltip"
        grouped={true}
      >
        <Dropdown
          options={maxTokensOptions}
          selectedValue={String(current.max_tokens)}
          onSelect={(value) => void update({ max_tokens: Number(value) })}
        />
      </SettingContainer>

      <SettingContainer
        title={t("visionSettings.imageMaxTokens.title")}
        description={t("visionSettings.imageMaxTokens.description")}
        descriptionMode="tooltip"
        grouped={true}
      >
        <Dropdown
          options={imageTokensOptions}
          selectedValue={String(current.image_max_tokens)}
          onSelect={(value) => void update({ image_max_tokens: Number(value) })}
        />
      </SettingContainer>

      <SettingContainer
        title={t("visionSettings.parallelSlots.title")}
        description={t("visionSettings.parallelSlots.description")}
        descriptionMode="tooltip"
        grouped={true}
      >
        <Dropdown
          options={slotsOptions}
          selectedValue={String(current.parallel_slots)}
          onSelect={(value) => void update({ parallel_slots: Number(value) })}
        />
      </SettingContainer>
    </SettingsGroup>
  );
};
