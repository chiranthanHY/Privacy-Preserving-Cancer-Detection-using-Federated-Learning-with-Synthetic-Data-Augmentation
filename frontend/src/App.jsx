import React, { useState } from 'react';
import Sidebar from './components/Sidebar';
import Topbar from './components/Topbar';
import DashboardView from './components/DashboardView';
import PredictionScanner from './components/PredictionScanner';

// Analysis tabs are rendered inside DashboardView as internal tabs,
// but also reachable from the sidebar directly by passing the activeTab through.
const DASHBOARD_SUBTABS = new Set(['comparison', 'training', 'dataset', 'privacy']);

function App() {
  const [activeTab, setActiveTab] = useState('dashboard');

  // If a sidebar Analysis tab is clicked, switch to Dashboard and pass the subtab
  const [dashSubtab, setDashSubtab] = useState('overview');

  const handleTabChange = (tab) => {
    if (DASHBOARD_SUBTABS.has(tab)) {
      setDashSubtab(tab);
      setActiveTab('dashboard');
    } else {
      setActiveTab(tab);
      setDashSubtab('overview');
    }
  };

  return (
    <div className="flex h-screen bg-surface overflow-hidden">
      <Sidebar activeTab={activeTab === 'dashboard' ? dashSubtab || 'dashboard' : activeTab} setActiveTab={handleTabChange} />

      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <Topbar activeTab={activeTab} dashSubtab={dashSubtab} />

        <main className="flex-1 overflow-y-auto flex flex-col min-h-0">
          {activeTab === 'dashboard' && (
            <DashboardView externalTab={dashSubtab} setExternalTab={setDashSubtab} />
          )}
          {activeTab === 'scanner' && <PredictionScanner />}
          {activeTab === 'projects' && (
            <div className="p-8 text-textSecondary text-center">Projects view coming soon…</div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
