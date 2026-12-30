import { Link, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { AuthProvider, useAuth } from "./auth/AuthContext";
import { LabProvider } from "./lab/LabProvider";
import { AuthPage, ChapterPage, ChapterSixPage, ExercisesPage, GlossaryPage, HomePage, ReproducibilityPage } from "./pages/CoursePages";
import { LabPage } from "./pages/LabPage";
import { Unit2ChapterPage, Unit2CreditsPage, Unit2ExercisesPage, Unit2Home, Unit2ReproPage } from "./pages/Unit2Pages";
import { CHAPTERS } from "./content/course";
import { UNIT2_ORDER } from "./content/unit2";

function Shell() {
  const { account, progress, signOut, saveNotice } = useAuth();
  const done = CHAPTERS.filter((c) => progress.chapters[c.id]?.done).length;
  const unit2Done = UNIT2_ORDER.filter((id) => progress.chapters[id]?.done).length;
  const location = useLocation();
  const params = new URLSearchParams(location.search);
  const dataset = params.get("dataset");
  const model = params.get("model");
  const onUnit2 = location.pathname.startsWith("/ensembles")
    || (location.pathname === "/lab" && (dataset === "credit" || dataset === "digits" || (dataset === "bank" && Boolean(model) && model !== "gbdt")));
  return (
    <div className="site">
      <header className="site-nav">
        <Link to="/" className="site-name">ML Teaching Site</Link>
        <nav>
          <Link to="/">Unit 1 · Gradient Boosting</Link>
          <Link to="/ensembles">Unit 2 · Ensembles</Link>
          <Link to={onUnit2 ? "/lab?dataset=credit&tab=train" : "/lab"}>Lab</Link>
          <Link to={onUnit2 ? "/ensembles/exercises" : "/exercises"}>Exercises</Link>
          <Link to="/glossary">Glossary</Link>
          <Link to={onUnit2 ? "/ensembles/reproducibility" : "/reproducibility"}>Reproducibility</Link>
          {onUnit2 && <Link to="/ensembles/credits">Data & credits</Link>}
        </nav>
        <div className="site-account">
          <span>Unit 1 · {done} / 9</span>
          <span>Unit 2 · {unit2Done} / 12</span>
          {saveNotice && <span className="boot-error">{saveNotice}</span>}
          {account ? (
            <>
              <span>{account.name}</span>
              <button className="btn" onClick={signOut}>Sign out</button>
            </>
          ) : (
            <>
              <Link to="/sign-in">Sign in</Link>
              <Link to="/sign-up">Sign up</Link>
            </>
          )}
        </div>
      </header>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/learn/:id" element={<ChapterPage />} />
        <Route path="/learn/06/:lens" element={<ChapterSixPage />} />
        <Route path="/lab" element={<LabPage />} />
        <Route path="/exercises" element={<ExercisesPage />} />
        <Route path="/glossary" element={<GlossaryPage />} />
        <Route path="/reproducibility" element={<ReproducibilityPage />} />
        <Route path="/ensembles" element={<Unit2Home />} />
        <Route path="/ensembles/learn/:slug" element={<Unit2ChapterPage />} />
        <Route path="/ensembles/exercises" element={<Unit2ExercisesPage />} />
        <Route path="/ensembles/reproducibility" element={<Unit2ReproPage />} />
        <Route path="/ensembles/credits" element={<Unit2CreditsPage />} />
        <Route path="/sign-in" element={<AuthPage mode="in" />} />
        <Route path="/sign-up" element={<AuthPage mode="up" />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      <footer className="foot">
        <span>
          Data: UCI Bank Marketing (45,211 rows, CC BY 4.0); UCI Default of Credit Card Clients (30,000 rows, CC BY 4.0); MNIST subset (12,000 images, CC BY-SA 3.0). Unit 1 excludes <code>duration</code> by default.
        </span>
        <span className="build-sha" data-testid="build-sha">
          Commit: <code>{__BUILD_SHA__}</code>
        </span>
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <LabProvider>
        <Shell />
      </LabProvider>
    </AuthProvider>
  );
}
