import { MenuItem, TextField } from '@mui/material';
import { useModelConfig } from '@/context/ModelConfigContext';
import { MODEL_PRESETS, computeParams, formatCount } from '@/core';

/**
 * Global model selector. Because the model lives in context, changing it here
 * updates every open visualization at once.
 */
export function ModelPicker({ size = 'small', width = 240 }: { size?: 'small' | 'medium'; width?: number | string }) {
  const { model, setModel } = useModelConfig();
  return (
    <TextField
      select
      size={size}
      label="Model"
      value={model.name}
      onChange={(e) => {
        const next = MODEL_PRESETS.find((m) => m.name === e.target.value);
        if (next) setModel(next);
      }}
      sx={{ minWidth: width }}
    >
      {MODEL_PRESETS.map((m) => {
        const p = computeParams(m).total;
        return (
          <MenuItem key={m.name} value={m.name}>
            {m.name} · {formatCount(p)}
          </MenuItem>
        );
      })}
    </TextField>
  );
}
