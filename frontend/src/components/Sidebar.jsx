import React from 'react';
import {
  LayoutDashboard,
  ScanLine,
  FolderKanban,
  Users,
  Settings,
  HelpCircle,
  BookOpen,
  GitCompare,
  Activity,
  Database,
  Shield,
} from 'lucide-react';

const PRODUCT_NAV = [
  { id: 'dashboard', label: 'Dashboard',      icon: LayoutDashboard },
  { id: 'scanner',   label: 'CT Scanner',     icon: ScanLine },
];

const ANALYSIS_NAV = [
  { id: 'comparison', label: 'Model Compare', icon: GitCompare },
  { id: 'training',   label: 'FL Training',   icon: Activity },
  { id: 'dataset',    label: 'Dataset',       icon: Database },
  { id: 'privacy',    label: 'Privacy',       icon: Shield },
];

const WORKSPACE_NAV = [
  { id: null, label: 'Team',     icon: Users },
  { id: null, label: 'Settings', icon: Settings },
];

export default function Sidebar({ activeTab, setActiveTab }) {
  return (
    <aside className="w-60 bg-sidebar border-r border-border h-screen flex flex-col shrink-0">
      {/* Logo */}
      <div className="p-5 border-b border-border flex items-center gap-2.5">
        <div className="w-7 h-7 rounded-lg bg-primary/10 border border-primary/30 flex items-center justify-center">
          <LayoutDashboard className="w-4 h-4 text-primary" />
        </div>
        <span className="font-semibold text-base tracking-tight text-textPrimary">MedFL</span>
        <span className="ml-auto text-[10px] bg-primary/10 text-primary border border-primary/20 rounded px-1.5 py-0.5 font-medium">v1.0</span>
      </div>

      {/* Nav */}
      <div className="flex-1 overflow-y-auto py-4 space-y-5">
        <NavSection label="Product" items={PRODUCT_NAV} activeTab={activeTab} setActiveTab={setActiveTab} />
        <NavSection label="Analysis" items={ANALYSIS_NAV} activeTab={activeTab} setActiveTab={setActiveTab} />
        <NavSection label="Workspace" items={WORKSPACE_NAV} activeTab={activeTab} setActiveTab={setActiveTab} />
      </div>

      {/* Footer */}
      <div className="p-4 border-t border-border space-y-1">
        <NavItem icon={<HelpCircle className="w-4 h-4" />} label="Help Center" />
        <NavItem icon={<BookOpen className="w-4 h-4" />} label="Documentation" />
        <p className="text-[10px] text-textSecondary px-3 pt-2">© 2026 MedFL Inc.</p>
      </div>
    </aside>
  );
}

function NavSection({ label, items, activeTab, setActiveTab }) {
  return (
    <div className="px-3">
      <p className="text-[10px] font-semibold text-textSecondary uppercase tracking-widest mb-1.5 px-3">{label}</p>
      <nav className="space-y-0.5">
        {items.map(({ id, label, icon: Icon }) => (
          <NavItem
            key={label}
            icon={<Icon className="w-4 h-4" />}
            label={label}
            active={activeTab === id}
            onClick={id ? () => setActiveTab(id) : undefined}
          />
        ))}
      </nav>
    </div>
  );
}

function NavItem({ icon, label, active, onClick }) {
  return (
    <button
      onClick={onClick}
      className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-all ${
        active
          ? 'bg-primary/10 text-primary border border-primary/20'
          : 'text-textSecondary hover:bg-zinc-900 hover:text-textPrimary border border-transparent'
      }`}
    >
      <span className={active ? 'text-primary' : ''}>{icon}</span>
      {label}
      {active && <span className="ml-auto w-1.5 h-1.5 rounded-full bg-primary" />}
    </button>
  );
}
