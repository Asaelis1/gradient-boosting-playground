import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  fetchSession,
  loadLocalProgress,
  saveLocalProgress,
  saveRemoteProgress,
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
  ready: boolean;
  signUp: (name: string, email: string, password: string) => Promise<void>;
  signIn: (email: string, password: string) => Promise<void>;
  signOut: () => void;
  markChapter: (id: string, checkpoint?: CheckpointAnswer) => void;
  saveExercise: (id: string, answer: CheckpointAnswer) => void;
  savePreset: (preset: SavedPreset) => void;
  saveNotice: string | null;
}

const AuthContext = createContext<AuthValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [account, setAccount] = useState<Account | null>(null);
  const [progress, setProgress] = useState<ProgressState>(() => loadLocalProgress());
  const [ready, setReady] = useState(false);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const progressRef = useRef(progress);
  const accountRef = useRef(account);
  progressRef.current = progress;
  accountRef.current = account;

  useEffect(() => {
    fetchSession()
      .then((session) => {
        if (session.account && session.progress) {
          setAccount(session.account);
          setProgress(session.progress);
        }
      })
      .catch(() => {
        // Signed-out reading still works if the session check fails.
      })
      .finally(() => setReady(true));
  }, []);

  const persist = (update: (prev: ProgressState) => ProgressState) => {
    const next = update(progressRef.current);
    progressRef.current = next;
    setProgress(next);
    if (accountRef.current) {
      void saveRemoteProgress(next).then(() => setSaveNotice(null)).catch((error: unknown) => {
        setSaveNotice(error instanceof Error ? error.message : "Progress could not be saved.");
      });
    } else saveLocalProgress(next);
  };

  const value = useMemo<AuthValue>(
    () => ({
      account,
      progress,
      ready,
      saveNotice,
      signUp: async (name, email, password) => {
        const next = await signUp(name, email, password, loadLocalProgress());
        setAccount(next.account);
        setProgress(next.progress);
      },
      signIn: async (email, password) => {
        const next = await signIn(email, password, loadLocalProgress());
        setAccount(next.account);
        setProgress(next.progress);
      },
      signOut: () => {
        void signOut();
        setAccount(null);
        setProgress(loadLocalProgress());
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
        persist((prev) => ({ ...prev, presets: [preset, ...prev.presets.filter((p) => p.id !== preset.id)].slice(0, 40) }));
      },
    }),
    [account, progress, ready, saveNotice],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
