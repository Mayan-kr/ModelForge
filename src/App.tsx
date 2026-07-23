import { ThemeProvider, CssBaseline } from '@mui/material';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { theme } from '@/theme/theme';
import { LearningModeProvider } from '@/context/LearningModeContext';
import { ModelConfigProvider } from '@/context/ModelConfigContext';
import { AppShell } from '@/components/layout/AppShell';
import { HomePage } from '@/pages/HomePage';
import { TransformerPage } from '@/pages/TransformerPage';
import { ParametersPage } from '@/pages/ParametersPage';
import { LoRAPage } from '@/pages/LoRAPage';
import { MemoryPage } from '@/pages/MemoryPage';
import { ComparePage } from '@/pages/ComparePage';
import { GPUPage } from '@/pages/GPUPage';
import { FlopsPage } from '@/pages/FlopsPage';
import { QuantizationPage } from '@/pages/QuantizationPage';
import { AttentionPage } from '@/pages/AttentionPage';
import { ModelsPage } from '@/pages/ModelsPage';
import { ComingSoonPage } from '@/pages/ComingSoonPage';
import { NAV_ITEMS } from '@/config/navigation';

export default function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <LearningModeProvider>
        <ModelConfigProvider>
          <BrowserRouter>
            <Routes>
              <Route element={<AppShell />}>
                <Route index element={<HomePage />} />
                <Route path="/transformer" element={<TransformerPage />} />
                <Route path="/parameters" element={<ParametersPage />} />
                <Route path="/lora" element={<LoRAPage />} />
                <Route path="/memory" element={<MemoryPage />} />
                <Route path="/compare" element={<ComparePage />} />
                <Route path="/gpu" element={<GPUPage />} />
                <Route path="/flops" element={<FlopsPage />} />
                <Route path="/quantization" element={<QuantizationPage />} />
                <Route path="/attention" element={<AttentionPage />} />
                <Route path="/models" element={<ModelsPage />} />
                {/* Declared-but-not-yet-built modules resolve to a themed placeholder. */}
                {NAV_ITEMS.filter((i) => !i.available).map((i) => (
                  <Route key={i.id} path={i.path} element={<ComingSoonPage item={i} />} />
                ))}
              </Route>
            </Routes>
          </BrowserRouter>
        </ModelConfigProvider>
      </LearningModeProvider>
    </ThemeProvider>
  );
}
