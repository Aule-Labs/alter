import { lazy, Suspense } from "react";
import { Landing } from "./pages/Landing.js";

const Workbench = lazy(() => import("./pages/Workbench.js").then((module) => ({ default: module.Workbench })));

export function App() {
  const path = window.location.pathname.replace(/\/+$/, "");
  return path.endsWith("/workbench")
    ? <Suspense fallback={<main className="workbench-loading" role="status">Loading workbench…</main>}><Workbench /></Suspense>
    : <Landing />;
}
