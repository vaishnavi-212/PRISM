import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { LiveProvider } from "./hooks/useLive";
import { useAuth } from "./hooks/useAuth";
import Login from "./pages/Login";
import Overview from "./pages/Overview";
import Workloads from "./pages/Workloads";
import Experiments from "./pages/Experiments";
import Runs from "./pages/Runs";
import Datasets from "./pages/Datasets";
import Alioth from "./pages/Alioth";
import Models from "./pages/Models";
import Scheduler from "./pages/Scheduler";
import Decisions from "./pages/Decisions";
import Evaluation from "./pages/Evaluation";
import Jobs from "./pages/Jobs";
import Admin from "./pages/Admin";

const qc = new QueryClient({ defaultOptions: { queries: { staleTime: 5000, retry: 1, refetchOnWindowFocus: false } } });

function Protected() {
  const user = useAuth();
  if (!user) return <Navigate to="/login" replace />;
  return <LiveProvider><Layout /></LiveProvider>;
}

export default function App() {
  return (
    <QueryClientProvider client={qc}>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route element={<Protected />}>
            <Route index element={<Overview />} />
            <Route path="workloads" element={<Workloads />} />
            <Route path="experiments" element={<Experiments />} />
            <Route path="runs" element={<Runs />} />
            <Route path="datasets" element={<Datasets />} />
            <Route path="alioth" element={<Alioth />} />
            <Route path="models" element={<Models />} />
            <Route path="scheduler" element={<Scheduler />} />
            <Route path="decisions" element={<Decisions />} />
            <Route path="evaluation" element={<Evaluation />} />
            <Route path="jobs" element={<Jobs />} />
            <Route path="admin" element={<Admin />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
