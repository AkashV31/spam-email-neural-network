import { Suspense, lazy, useEffect, useState } from "react";
import { Navigate, Routes, Route, useLocation } from "react-router-dom";
import Sidebar from "./components/Sidebar";
import TopBar from "./components/TopBar";
import { checkHealth } from "./services/api";

const Dashboard = lazy(() => import("./pages/Dashboard"));
const Analyze = lazy(() => import("./pages/Analyze"));
const Architecture = lazy(() => import("./pages/Architecture"));
const Evaluation = lazy(() => import("./pages/Evaluation"));
const About = lazy(() => import("./pages/About"));

const PAGE_META = {
  "/": { title: "Dashboard", subtitle: "Overview of your spam detection activity" },
  "/analyze": { title: "Analyze an Email", subtitle: "Real-time neural network classification" },
  "/architecture": { title: "Model Architecture", subtitle: "How the neural network works" },
  "/evaluation": { title: "Model Evaluation", subtitle: "Metrics from the held-out test set" },
  "/about": { title: "About Project", subtitle: "Overview, stack, and dataset notes" },
};

export default function App() {
  const [openPath, setOpenPath] = useState(null);
  const [health, setHealth] = useState(null);
  const location = useLocation();

  useEffect(() => {
    let active = true;
    const refreshHealth = () => {
      checkHealth().then((data) => {
        if (active) setHealth(data);
      });
    };
    refreshHealth();
    // Poll periodically so status updates if backend starts later
    const interval = setInterval(refreshHealth, 15000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  const sidebarOpen = openPath === location.pathname;
  const meta = PAGE_META[location.pathname] || PAGE_META["/"];

  return (
    <div className="min-h-screen flex">
      <Sidebar open={sidebarOpen} onClose={() => setOpenPath(null)} />
      <div className="flex-1 min-w-0 flex flex-col">
        <TopBar
          title={meta.title}
          subtitle={meta.subtitle}
          onMenuClick={() => setOpenPath(location.pathname)}
          health={health}
        />
        <main className="flex-1 px-5 lg:px-8 py-6 lg:py-8">
          <Suspense
            fallback={
              <div className="py-16 text-center text-[13px] text-[var(--color-text-muted)]">
                Loading view...
              </div>
            }
          >
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/analyze" element={<Analyze />} />
              <Route path="/architecture" element={<Architecture />} />
              <Route path="/evaluation" element={<Evaluation />} />
              <Route path="/about" element={<About />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </main>
      </div>
    </div>
  );
}
