import { Link, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider, useAuth } from "./auth/AuthContext";
import { LabProvider } from "./lab/LabProvider";
import { AuthPage, ChapterPage, ChapterSixPage, ExercisesPage, GlossaryPage, HomePage, ReproducibilityPage } from "./pages/CoursePages";
import { LabPage } from "./pages/LabPage";
import { CHAPTERS } from "./content/course";

function Shell() {
  const { account, progress, signOut } = useAuth();
  const done = CHAPTERS.filter((c) => progress.chapters[c.id]?.done).length;
  return (
    <div className="site">
      <header className="site-nav">
        <Link to="/" className="site-name">Gradient Boosting Course</Link>
        <nav>
          <Link to="/">Course</Link>
          <Link to="/lab">Lab</Link>
          <Link to="/exercises">Exercises</Link>
          <Link to="/glossary">Glossary</Link>
          <Link to="/reproducibility">Reproducibility</Link>
        </nav>
        <div className="site-account">
          <span>Progress {done} / 9</span>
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
        <Route path="/sign-in" element={<AuthPage mode="in" />} />
        <Route path="/sign-up" element={<AuthPage mode="up" />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      <footer className="foot">
        <span>
          Data: S. Moro, P. Cortez &amp; P. Rita, UCI Bank Marketing (45,211 rows, CC BY 4.0). Chronological year reconstructed (2008–2010); <code>duration</code> excluded by default.
        </span>
        <span className="build-sha" data-testid="build-sha">
          Source parent: <code>{__BUILD_SHA__}</code>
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
