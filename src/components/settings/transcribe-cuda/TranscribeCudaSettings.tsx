import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { ErrorKind } from "@/bindings";
import { Alert } from "@/components/ui/Alert";
import { Button } from "@/components/ui/Button";
import { Dialog } from "@/components/ui/Dialog";
import { SettingsGroup } from "@/components/ui/SettingsGroup";
import { ToggleSwitch } from "@/components/ui/ToggleSwitch";
import { useTranscribeCudaStore } from "./transcribeCudaStore";

const MIB = 1024 * 1024;
const GIB = 1024 * MIB;

const formatBytes = (bytes: number): string => {
  if (bytes >= GIB) return `${(bytes / GIB).toFixed(2)} GB`;
  if (bytes >= MIB) return `${(bytes / MIB).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
};

const formatVram = (mib: number): string =>
  mib >= 1024 ? `${(mib / 1024).toFixed(1)} GB` : `${mib} MB`;

const formatEta = (
  secs: number,
  minutesLabel: string,
  hoursLabel: string,
): string => {
  const mins = Math.max(1, Math.round(secs / 60));
  return mins >= 60
    ? `${Math.floor(mins / 60)} ${hoursLabel} ${mins % 60} ${minutesLabel}`
    : `${mins} ${minutesLabel}`;
};

const errorMessageKey = (kind: ErrorKind): string => {
  switch (kind) {
    case "network":
      return "transcribeCuda.errors.network";
    case "disk_full":
      return "transcribeCuda.errors.diskFull";
    case "hash":
      return "transcribeCuda.errors.hash";
    case "source_gone":
      return "transcribeCuda.errors.sourceGone";
    case "host":
      return "transcribeCuda.errors.host";
    case "cuda_failed":
    case "engine_check":
      return "transcribeCuda.errors.cudaFailed";
    case "tar":
      return "transcribeCuda.errors.tar";
    case "other":
    default:
      return "transcribeCuda.errors.other";
  }
};

export const TranscribeCudaSettings: React.FC = () => {
  const { t } = useTranslation();
  const {
    plan,
    view,
    lastDevices,
    actionError,
    busy,
    init,
    install,
    cancel,
    discard,
    setEnabled,
    uninstall,
    dismissError,
    dismissSuccess,
  } = useTranscribeCudaStore();
  const [confirmDelete, setConfirmDelete] = useState(false);

  useEffect(() => {
    init();
  }, [init]);

  if (!plan || !plan.supported || (!plan.nvidia && !plan.installed)) {
    return null;
  }

  const running = view.state === "running";
  const progress = running ? view.progress : null;
  const lowSpace =
    !plan.installed &&
    plan.free_space_bytes !== null &&
    plan.free_space_bytes < plan.required_space_bytes;

  const statusBadge = (() => {
    if (plan.installed && plan.enabled && plan.cuda_fallback_active) {
      return {
        label: t("transcribeCuda.status.fallback"),
        className: "bg-warning-wash text-warning",
      };
    }
    if (plan.installed && plan.enabled) {
      return {
        label: t("transcribeCuda.status.active"),
        className: "bg-moss-wash text-moss",
      };
    }
    if (plan.installed) {
      return {
        label: t("transcribeCuda.status.disabled"),
        className: "bg-wash text-ink-3",
      };
    }
    return {
      label: t("transcribeCuda.status.vulkan"),
      className: "bg-wash text-ink-3",
    };
  })();

  const progressPercent =
    progress && progress.overall_total > 0
      ? Math.min(
          100,
          Math.round((progress.overall_done / progress.overall_total) * 100),
        )
      : 0;

  const progressStats = (() => {
    if (!progress) return "";
    const parts = [
      t("transcribeCuda.progressRatio", {
        done: formatBytes(progress.overall_done),
        total: formatBytes(progress.overall_total),
      }),
    ];
    if (progress.bytes_per_sec > 0) {
      parts.push(
        t("transcribeCuda.progressSpeed", {
          speed: formatBytes(progress.bytes_per_sec),
        }),
      );
    }
    if (progress.eta_secs !== null) {
      parts.push(
        t("transcribeCuda.progressEta", {
          eta: formatEta(
            progress.eta_secs,
            t("transcribeCuda.minutesShort"),
            t("transcribeCuda.hoursShort"),
          ),
        }),
      );
    }
    return parts.join(" · ");
  })();

  const handleConfirmDelete = async () => {
    setConfirmDelete(false);
    await uninstall();
  };

  return (
    <SettingsGroup
      title={t("transcribeCuda.title")}
      description={t("transcribeCuda.description")}
    >
      <div className="px-4 py-3 flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="text-sm font-medium truncate">
            {plan.gpu_name
              ? t("transcribeCuda.gpuFound", {
                  name: plan.gpu_name,
                  vram: formatVram(plan.gpu_vram_mib ?? 0),
                })
              : t("transcribeCuda.gpuNotFound")}
          </div>
          <div className="text-xs text-ink-3">
            {t("transcribeCuda.versionInfo", {
              version: plan.transcribe_version,
            })}
          </div>
        </div>
        <span
          className={`shrink-0 rounded-full px-2.5 py-0.5 text-xs font-medium ${statusBadge.className}`}
        >
          {statusBadge.label}
        </span>
      </div>

      {plan.installed && plan.enabled && plan.cuda_fallback_active && (
        <div className="px-4 pb-3">
          <Alert variant="warning">{t("transcribeCuda.fallbackNotice")}</Alert>
        </div>
      )}

      {lastDevices.length > 0 && !running && (
        <div className="px-4 pb-3">
          <Alert variant="success">
            <div className="flex items-center justify-between gap-3">
              <span>
                {t("transcribeCuda.ready", {
                  devices: lastDevices.join(", "),
                })}
              </span>
              <Button variant="ghost" size="sm" onClick={dismissSuccess}>
                {t("transcribeCuda.dismiss")}
              </Button>
            </div>
          </Alert>
        </div>
      )}

      {running && progress && (
        <div className="px-4 py-3 space-y-2">
          <div className="flex items-center justify-between gap-2 text-sm">
            <span>
              {t(`transcribeCuda.phase.${progress.phase}`, {
                attempt: progress.attempt,
                seconds: progress.retry_in_secs ?? 0,
              })}
            </span>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => void cancel()}
            >
              {t("transcribeCuda.cancel")}
            </Button>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-wash">
            <div
              className="h-full bg-logo-primary transition-all duration-200"
              style={{ width: `${progressPercent}%` }}
            />
          </div>
          <div className="text-xs text-ink-3">{progressStats}</div>
        </div>
      )}

      {(view.state === "error" || actionError !== null) && !running && (
        <div className="px-4 py-3">
          <Alert variant="error">
            <div className="space-y-2">
              <div>
                {view.state === "error"
                  ? t(errorMessageKey(view.kind))
                  : actionError}
              </div>
              {view.state === "error" && view.message && (
                <div className="text-xs opacity-80 break-words">
                  {view.message}
                </div>
              )}
              <div className="flex items-center gap-2 pt-1">
                {plan.package_configured && plan.nvidia && !plan.installed && (
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={busy || lowSpace}
                    onClick={() => void install()}
                  >
                    {t("transcribeCuda.retry")}
                  </Button>
                )}
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => void dismissError()}
                >
                  {t("transcribeCuda.dismiss")}
                </Button>
              </div>
            </div>
          </Alert>
        </div>
      )}

      {!plan.installed && !running && (
        <div className="px-4 py-3 space-y-3">
          {!plan.package_configured ? (
            <Alert variant="info">{t("transcribeCuda.notPublished")}</Alert>
          ) : (
            <>
              <div className="space-y-1 text-xs text-ink-3">
                <div>
                  {t("transcribeCuda.downloadInfo", {
                    size: formatBytes(plan.download_total_bytes),
                  })}
                </div>
                <div>
                  {plan.reuses_translate_cudart
                    ? t("transcribeCuda.reusesTranslateRuntime")
                    : t("transcribeCuda.includesRuntime")}
                </div>
              </div>

              {lowSpace && (
                <Alert variant="warning">
                  {t("transcribeCuda.lowSpace", {
                    needed: formatBytes(plan.required_space_bytes),
                    free: formatBytes(plan.free_space_bytes ?? 0),
                  })}
                </Alert>
              )}

              {plan.partial_bytes > 0 ? (
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs text-ink-3">
                    {t("transcribeCuda.paused", {
                      size: formatBytes(plan.partial_bytes),
                    })}
                  </span>
                  <div className="flex items-center gap-2">
                    <Button
                      variant="primary"
                      size="sm"
                      disabled={busy || lowSpace}
                      onClick={() => void install()}
                    >
                      {t("transcribeCuda.resume")}
                    </Button>
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={busy}
                      onClick={() => void discard()}
                    >
                      {t("transcribeCuda.discard")}
                    </Button>
                  </div>
                </div>
              ) : (
                <div className="flex items-center justify-end">
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={busy || lowSpace || !plan.nvidia}
                    onClick={() => void install()}
                  >
                    {t("transcribeCuda.install")}
                  </Button>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {plan.installed && !running && (
        <>
          <ToggleSwitch
            checked={plan.enabled}
            onChange={(checked) => void setEnabled(checked)}
            disabled={busy}
            isUpdating={busy}
            label={t("transcribeCuda.enable.title")}
            description={t("transcribeCuda.enable.description")}
            descriptionMode="tooltip"
            grouped={true}
          />
          <div className="px-4 py-3 flex items-center justify-between gap-3">
            <span className="text-xs text-ink-3">
              {t("transcribeCuda.installedSize", {
                size: formatBytes(plan.installed_bytes),
              })}
            </span>
            <Button
              variant="danger-ghost"
              size="sm"
              disabled={busy}
              onClick={() => setConfirmDelete(true)}
            >
              {t("transcribeCuda.delete")}
            </Button>
          </div>
        </>
      )}

      <Dialog
        open={confirmDelete}
        title={t("transcribeCuda.deleteDialog.title")}
        closeLabel={t("transcribeCuda.cancel")}
        onOpenChange={(next) => !next && setConfirmDelete(false)}
        footer={
          <div className="flex justify-end gap-2">
            <Button
              variant="secondary"
              onClick={() => setConfirmDelete(false)}
            >
              {t("transcribeCuda.cancel")}
            </Button>
            <Button
              variant="danger"
              onClick={() => void handleConfirmDelete()}
            >
              {t("transcribeCuda.deleteDialog.confirm")}
            </Button>
          </div>
        }
      >
        <p className="text-sm text-ink-2">
          {t("transcribeCuda.deleteDialog.body")}
        </p>
      </Dialog>
    </SettingsGroup>
  );
};
