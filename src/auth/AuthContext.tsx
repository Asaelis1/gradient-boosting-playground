import { createContext, useContext, useMemo, useRef, useState, type ReactNode } from "react";
import {
  currentAccount,
  loadProgress,
  progressOwner,
  saveProgress,
  signIn,
  signOut,
  signUp,
  type Account,
  type CheckpointAnswer,
  type ProgressState,
  type SavedPreset,
} from "./store";

interface AuthValue {
  account: Account | null;
  progress: ProgressState;
  signUp: (name: string, email: string, password: string) => Promise<void>;
  signIn: (email: string, password: string) => Promise<void>;
  signOut: () => void;
  markChapter: (id: string, checkpoint?: CheckpointAnswer) => void;
  saveExercise: (id: string, answer: CheckpointAnswer) => void;
  savePreset: (preset: SavedPreset) => void;
}

const AuthContext = createContext<AuthValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [account, setAccount] = useState<Account | null>(() => currentAccount());
  const [progress, setProgress] = useState<ProgressState>(() => loadProgress(progressOwner(currentAccount())));
  const progressRef = useRef(progress);
  const accountRef = useRef(account);
  progressRef.current = progress;
  accountRef.current = account;

  const persist = (update: (prev: ProgressState) => ProgressState, owner = progressOwner(accountRef.current)) => {
    const next = update(progressRef.current);
    progressRef.current = next;
    setProgress(next);
    saveProgress(owner, next);
  };

  const value = useMemo<AuthValue>(
    () => ({
      account,
      progress,
      signUp: async (name, email, password) => {
        const next = await signUp(name, email, password);
        setAccount(next);
        setProgress(loadProgress(next.id));
      },
      signIn: async (email, password) => {
        const next = await signIn(email, password);
        setAccount(next);
        setProgress(loadProgress(next.id));
      },
      signOut: () => {
        signOut();
        setAccount(null);
        setProgress(loadProgress("anon"));
      },
      markChapter: (id, checkpoint) => {
        persist((prev) => ({
          ...prev,
          chapters: {
            ...prev.chapters,
            [id]: { done: true, checkpoint: checkpoint ?? prev.chapters[id]?.checkpoint },
          },
        }));
      },
      saveExercise: (id, answer) => {
        persist((prev) => ({ ...prev, exercises: { ...prev.exercises, [id]: answer } }));
      },
      savePreset: (preset) => {
        persist((prev) => ({ ...prev, presets: [preset, ...prev.presets.filter((p) => p.id !== preset.id)] }));
      },
    }),
    [account, progress],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
