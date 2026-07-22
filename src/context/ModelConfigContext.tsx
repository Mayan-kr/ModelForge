import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';
import type { LoRAConfig, ModelConfig } from '@/core';
import { DEFAULT_MODEL, DEFAULT_LORA } from '@/core';

/**
 * Shared model + LoRA configuration.
 *
 * The chosen model and adapter settings are global so switching model on one
 * page (e.g. the Memory Calculator) carries into the Transformer and LoRA
 * visualizers, keeping the whole exploration coherent.
 */
interface ModelConfigValue {
  model: ModelConfig;
  setModel: (m: ModelConfig) => void;
  lora: LoRAConfig;
  setLora: (l: LoRAConfig) => void;
  updateLora: (patch: Partial<LoRAConfig>) => void;
}

const ModelConfigContext = createContext<ModelConfigValue | null>(null);

export function ModelConfigProvider({ children }: { children: ReactNode }) {
  const [model, setModel] = useState<ModelConfig>(DEFAULT_MODEL);
  const [lora, setLora] = useState<LoRAConfig>(DEFAULT_LORA);

  const value = useMemo<ModelConfigValue>(
    () => ({
      model,
      setModel,
      lora,
      setLora,
      updateLora: (patch) => setLora((prev) => ({ ...prev, ...patch })),
    }),
    [model, lora],
  );

  return <ModelConfigContext.Provider value={value}>{children}</ModelConfigContext.Provider>;
}

export function useModelConfig(): ModelConfigValue {
  const ctx = useContext(ModelConfigContext);
  if (!ctx) throw new Error('useModelConfig must be used within ModelConfigProvider');
  return ctx;
}
