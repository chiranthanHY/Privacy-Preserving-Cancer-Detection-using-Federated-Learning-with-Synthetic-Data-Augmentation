import React, { useEffect, useState } from 'react';
import { ArrowUpRight, ArrowDownRight, LayoutDashboard, GitCompare, Activity, Database, Shield } from 'lucide-react';
import {
  Chart as ChartJS,
  CategoryScale, LinearScale, PointElement,
  LineElement, BarElement, Title, Tooltip, Legend, Filler
} from 'chart.js';
import { Bar, Line } from 'react-chartjs-2';
import { fetchMetrics } from '../api/client';
import ModelComparisonChart from './ModelComparisonChart';
import RoundTable from './RoundTable';
import NodeHeatmap from './NodeHeatmap';
import ConfusionMatrix from './ConfusionMatrix';
import PrivacySection from './PrivacySection';
import DatasetStats from './DatasetStats';

ChartJS.register(
  CategoryScale, LinearScale, PointElement,
  LineElement, BarElement, Title, Tooltip, Legend, Filler
);

const TABS = [
  { id: 'overview',    label: 'Overview',      icon: LayoutDashboard },
  { id: 'comparison',  label: 'Model Compare', icon: GitCompare },
  { id: 'training',    label: 'FL Training',   icon: Activity },
  { id: 'dataset',     label: 'Dataset',       icon: Database },
  { id: 'privacy',     label: 'Privacy',       icon: Shield },
];

const chartOpts = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { display: false },
    tooltip: {
      backgroundColor: '#111111', titleColor: '#fff',
      bodyColor: '#a1a1aa', borderColor: '#27272a', borderWidth: 1,
      padding: 10, displayColors: false,
    },
  },
  scales: {
    x: { grid: { display: false }, ticks: { color: '#a1a1aa', font: { size: 11 } } },
    y: { grid: { color: '#27272a' }, ticks: { color: '#a1a1aa', font: { size: 11 }, maxTicksLimit: 5 } },
  },
};

export default function DashboardView({ externalTab, setExternalTab }) {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState(externalTab || 'overview');

  // Sync when sidebar drives the tab
  useEffect(() => {
    if (externalTab && externalTab !== activeTab) setActiveTab(externalTab);
  }, [externalTab]);

  const handleTabChange = (tab) => {
    setActiveTab(tab);
    if (setExternalTab) setExternalTab(tab);
  };

  useEffect(() => {
    fetchMetrics().then(d => { setMetrics(d); setLoading(false); });
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64 gap-3">
        <div className="w-2 h-2 bg-primary rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
        <div className="w-2 h-2 bg-primary rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
        <div className="w-2 h-2 bg-primary rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
      </div>
    );
  }

  if (!metrics) {
    return (
      <div className="p-8 text-red-400 flex items-center gap-2">
        <span className="text-xl">⚠</span> Failed to load metrics. Is the backend running on port 8000?
      </div>
    );
  }

  const { models, class_names: classNames, summary, confusion_matrices,
          training_config, augmentation_info, dataset_stats } = metrics;

  const fedAug  = models?.federated_augmented || {};
  const fedPlain = models?.federated || {};
  const central  = models?.centralized || {};

  const fmt = (v, digits = 2) =>
    v != null && !isNaN(v) ? `${(v * 100).toFixed(digits)}%` : '—';

  const kpis = [
    {
      title: 'FL + Aug Accuracy',
      value: fmt(summary?.augmented_accuracy),
      trend: summary?.augmented_accuracy && summary?.federated_accuracy
        ? `+${((summary.augmented_accuracy - summary.federated_accuracy) * 100).toFixed(1)}% vs plain FL`
        : 'Augmented model',
      positive: true,
      color: 'text-primary',
    },
    {
      title: 'Centralized Ceiling',
      value: fmt(summary?.centralized_accuracy),
      trend: 'Target benchmark',
      positive: true,
      color: 'text-indigo-400',
    },
    {
      title: 'Plain FL Accuracy',
      value: fmt(summary?.federated_accuracy),
      trend: summary?.federated_accuracy && summary?.centralized_accuracy
        ? `${(((summary.federated_accuracy - summary.centralized_accuracy)) * 100).toFixed(1)}% vs central`
        : 'FedAvg baseline',
      positive: (summary?.federated_accuracy || 0) >= (summary?.centralized_accuracy || 0),
      color: 'text-yellow-400',
    },
    {
      title: 'Global F1 Score',
      value: fedAug?.f1 != null ? `${(fedAug.f1 * 100).toFixed(2)}` : central?.f1 != null ? `${(central.f1 * 100).toFixed(2)}` : '—',
      trend: 'FL + Augmented model',
      positive: true,
      color: 'text-primary',
    },
  ];

  // Overview charts — real data
  const perClassLabels = classNames?.map(n => n.replace(' Carcinoma', '')) ||
    ['Adenocarcinoma', 'Large Cell', 'Squamous', 'Normal'];

  // Use augmented per-class if available, else centralized
  const perClassSource = fedAug?.per_class || central?.per_class;
  const perClassF1Data = perClassSource
    ? Object.values(perClassSource).map(c => +(c.f1 * 100).toFixed(2))
    : [];

  const f1ChartData = {
    labels: perClassLabels,
    datasets: [{
      label: fedAug?.per_class ? 'FL+Aug F1' : 'Centralized F1',
      data: perClassF1Data,
      backgroundColor: perClassLabels.map((_, i) =>
        ['rgba(99,102,241,0.5)', 'rgba(234,179,8,0.5)', 'rgba(34,197,94,0.5)', 'rgba(249,115,22,0.5)'][i]
      ),
      borderColor: ['#6366f1', '#eab308', '#22c55e', '#f97316'],
      borderWidth: 1.5,
      hoverBackgroundColor: ['rgba(99,102,241,0.8)', 'rgba(234,179,8,0.8)', 'rgba(34,197,94,0.8)', 'rgba(249,115,22,0.8)'],
    }],
  };

  // Convergence — prefer augmented, fall back to plain FL
  const convSource = (fedAug?.round_metrics?.length ? fedAug : fedPlain);
  const convLabels  = convSource?.round_metrics?.map(r => `R${r.round}`) || [];
  const convAcc     = convSource?.round_metrics?.map(r => +(r.accuracy * 100).toFixed(1)) || [];
  const convLoss    = convSource?.round_metrics?.map(r => +r.loss.toFixed(4)) || [];

  const convergenceData = {
    labels: convLabels,
    datasets: [
      {
        label: 'Test Accuracy',
        data: convAcc,
        borderColor: '#22c55e', borderWidth: 2.5,
        tension: 0.3, pointRadius: 4, pointBackgroundColor: '#22c55e',
        fill: true, backgroundColor: 'rgba(34,197,94,0.07)',
        yAxisID: 'y',
      },
      {
        label: 'Test Loss',
        data: convLoss,
        borderColor: '#f97316', borderWidth: 2,
        tension: 0.3, pointRadius: 4, pointBackgroundColor: '#f97316',
        fill: false, borderDash: [4, 4],
        yAxisID: 'y1',
      },
    ],
  };

  const dualAxisOpts = {
    ...chartOpts,
    plugins: {
      ...chartOpts.plugins,
      legend: {
        display: true,
        position: 'top',
        labels: { color: '#a1a1aa', font: { size: 11 }, boxWidth: 12, padding: 12 },
      },
    },
    scales: {
      x: chartOpts.scales.x,
      y: {
        ...chartOpts.scales.y,
        position: 'left',
        ticks: { ...chartOpts.scales.y.ticks, callback: v => `${v}%` },
      },
      y1: {
        ...chartOpts.scales.y,
        position: 'right',
        grid: { drawOnChartArea: false },
        ticks: { color: '#a1a1aa', font: { size: 11 } },
      },
    },
  };

  const f1Opts = {
    ...chartOpts,
    scales: {
      ...chartOpts.scales,
      y: {
        ...chartOpts.scales.y,
        min: 50, max: 100,
        ticks: { ...chartOpts.scales.y.ticks, callback: v => `${v}%` },
      },
    },
  };

  return (
    <div className="flex flex-col h-full">
      {/* Internal tab bar */}
      <div className="border-b border-border bg-background px-6 flex items-center gap-1">
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => handleTabChange(id)}
            className={`flex items-center gap-1.5 px-3 py-3 text-sm font-medium border-b-2 transition-colors ${
              activeTab === id
                ? 'border-primary text-primary'
                : 'border-transparent text-textSecondary hover:text-textPrimary'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-6">

        {/* ── OVERVIEW ── */}
        {activeTab === 'overview' && (
          <div className="space-y-5">
            {/* KPI Cards */}
            <div className="grid grid-cols-4 gap-4">
              {kpis.map((kpi, i) => (
                <div key={i} className="bg-card border border-border p-5 hover:border-zinc-600 transition-colors">
                  <h3 className="text-textSecondary text-xs font-medium mb-4 uppercase tracking-wide">{kpi.title}</h3>
                  <div className={`text-3xl font-bold mb-3 ${kpi.color}`}>{kpi.value}</div>
                  <div className={`flex items-center text-xs font-medium ${kpi.positive ? 'text-primary' : 'text-yellow-400'}`}>
                    {kpi.positive ? <ArrowUpRight className="w-3 h-3 mr-1" /> : <ArrowDownRight className="w-3 h-3 mr-1" />}
                    {kpi.trend}
                  </div>
                </div>
              ))}
            </div>

            {/* Charts */}
            <div className="grid grid-cols-2 gap-4 h-[300px]">
              <div className="bg-card border border-border p-5 flex flex-col">
                <div className="mb-3">
                  <div className="flex items-center gap-2">
                    <h3 className="text-textPrimary font-semibold">Per-Class F1 Score</h3>
                    <span className="bg-primary/10 text-primary text-xs px-1.5 py-0.5 rounded">
                      {fedAug?.per_class ? 'FL+Aug' : 'Centralized'}
                    </span>
                  </div>
                  <p className="text-textSecondary text-xs mt-0.5">F1 scores for each lung cancer type</p>
                </div>
                <div className="flex-1 relative">
                  <Bar data={f1ChartData} options={f1Opts} />
                </div>
              </div>

              <div className="bg-card border border-border p-5 flex flex-col">
                <div className="mb-3">
                  <div className="flex items-center gap-2">
                    <h3 className="text-textPrimary font-semibold">FL Convergence</h3>
                    <span className="bg-primary/10 text-primary text-xs px-1.5 py-0.5 rounded">
                      {convSource === fedAug ? 'FL+Aug' : 'Plain FL'} · {convLabels.length} rounds
                    </span>
                  </div>
                  <p className="text-textSecondary text-xs mt-0.5">Accuracy & loss per federation round</p>
                </div>
                <div className="flex-1 relative">
                  <Line data={convergenceData} options={dualAxisOpts} />
                </div>
              </div>
            </div>

            {/* Quick stats row */}
            <div className="grid grid-cols-3 gap-4">
              {[
                {
                  label: 'Privacy Gain', sub: 'No raw data leaves nodes',
                  value: '100%', color: 'text-primary',
                },
                {
                  label: 'Augmentation Boost',
                  sub: 'Accuracy gain vs plain FL',
                  value: summary?.augmented_accuracy && summary?.federated_accuracy
                    ? `+${((summary.augmented_accuracy - summary.federated_accuracy) * 100).toFixed(1)}%`
                    : '—',
                  color: 'text-primary',
                },
                {
                  label: 'Classes',
                  sub: 'Lung cancer types classified',
                  value: '4', color: 'text-indigo-400',
                },
              ].map((s, i) => (
                <div key={i} className="bg-card border border-border p-4 flex items-center gap-4">
                  <div className={`text-4xl font-bold ${s.color}`}>{s.value}</div>
                  <div>
                    <p className="text-textPrimary text-sm font-semibold">{s.label}</p>
                    <p className="text-textSecondary text-xs">{s.sub}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ── MODEL COMPARISON ── */}
        {activeTab === 'comparison' && (
          <ModelComparisonChart models={models} classNames={classNames} />
        )}

        {/* ── FL TRAINING ── */}
        {activeTab === 'training' && (
          <div className="space-y-5">
            <NodeHeatmap federated={fedPlain} fedAug={fedAug} />
            <RoundTable federated={fedPlain} fedAug={fedAug} />
          </div>
        )}

        {/* ── DATASET ── */}
        {activeTab === 'dataset' && (
          <div className="space-y-5">
            <DatasetStats datasetStats={dataset_stats} classNames={classNames} />
            <ConfusionMatrix confusionMatrices={confusion_matrices} classNames={classNames} />
          </div>
        )}

        {/* ── PRIVACY ── */}
        {activeTab === 'privacy' && (
          <PrivacySection
            summary={summary}
            trainingConfig={training_config}
            augInfo={augmentation_info}
          />
        )}
      </div>
    </div>
  );
}
