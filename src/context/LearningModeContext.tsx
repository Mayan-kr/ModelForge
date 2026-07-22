import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';

/**
 * Learning Mode (Module 15).
 *
 * Every explanatory block in the app can render at three depths. The active
 * level is global so the whole site speaks at the reader's chosen level.
 */
export type LearningLevel = 'simple' | 'engineer' | 'research';

interface LearningModeValue {
  level: LearningLevel;
  setLevel: (l: LearningLevel) => void;
}

const LearningModeContext = createContext<LearningModeValue | null>(null);

const STORAGE_KEY = 'modelforge.learningLevel';

export function LearningModeProvider({ children }: { children: ReactNode }) {
  const [level, setLevelState] = useState<LearningLevel>(() => {
    const saved = typeof window !== 'undefined' ? window.localStorage.getItem(STORAGE_KEY) : null;
    return (saved as LearningLevel) ?? 'engineer';
  });

  const value = useMemo<LearningModeValue>(
    () => ({
      level,
      setLevel: (l) => {
        setLevelState(l);
        try {
          window.localStorage.setItem(STORAGE_KEY, l);
        } catch {
          /* ignore storage failures (private mode, etc.) */
        }
      },
    }),
    [level],
  );

  return <LearningModeContext.Provider value={value}>{children}</LearningModeContext.Provider>;
}

export function useLearningMode(): LearningModeValue {
  const ctx = useContext(LearningModeContext);
  if (!ctx) throw new Error('useLearningMode must be used within LearningModeProvider');
  return ctx;
}

export const LEARNING_LEVELS: { id: LearningLevel; label: string; hint: string }[] = [
  { id: 'simple', label: 'Simple', hint: 'Plain-English intuition, no math.' },
  { id: 'engineer', label: 'Engineer', hint: 'Shapes, formulas, practical trade-offs.' },
  { id: 'research', label: 'Research', hint: 'Precise definitions and references.' },
];
