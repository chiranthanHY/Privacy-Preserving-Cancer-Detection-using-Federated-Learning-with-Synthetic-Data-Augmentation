import React from 'react';
import { Sidebar as SidebarIcon, LayoutDashboard, GitCompare, Activity, Database, Shield, ScanLine, Send, Bell } from 'lucide-react';

const TAB_META = {
  dashboard:  { label: 'Dashboard',      icon: LayoutDashboard },
  scanner:    { label: 'CT Scanner',     icon: ScanLine },
  comparison: { label: 'Model Comparison', icon: GitCompare },
  training:   { label: 'FL Training',    icon: Activity },
  dataset:    { label: 'Dataset',        icon: Database },
  privacy:    { label: 'Privacy Analysis', icon: Shield },
  overview:   { label: 'Dashboard',      icon: LayoutDashboard },
};

export default function Topbar({ activeTab, dashSubtab }) {
  const key = (activeTab === 'dashboard' && dashSubtab && dashSubtab !== 'overview')
    ? dashSubtab
    : activeTab;

  const { label, icon: Icon } = TAB_META[key] || TAB_META.dashboard;

  return (
    <header className="h-12 border-b border-border bg-background flex items-center justify-between px-4 shrink-0">
      <div className="flex items-center gap-3">
        <button className="p-1.5 hover:bg-zinc-900 rounded-md text-textSecondary">
          <SidebarIcon className="w-4 h-4" />
        </button>
        <div className="flex items-center gap-2 text-textSecondary">
          <Icon className="w-4 h-4" />
          <span className="text-sm font-medium text-textPrimary">{label}</span>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <button className="p-1.5 hover:bg-zinc-900 rounded-full text-textSecondary border border-border">
          <Send className="w-3.5 h-3.5" />
        </button>
        <button className="p-1.5 hover:bg-zinc-900 rounded-full text-textSecondary border border-border">
          <Bell className="w-3.5 h-3.5" />
        </button>
        <div className="w-7 h-7 rounded-full bg-zinc-800 overflow-hidden border border-border">
          <img
            src="https://ui-avatars.com/api/?name=MedFL&background=22c55e&color=fff&length=1"
            alt="User"
            className="w-full h-full object-cover"
          />
        </div>
      </div>
    </header>
  );
}
