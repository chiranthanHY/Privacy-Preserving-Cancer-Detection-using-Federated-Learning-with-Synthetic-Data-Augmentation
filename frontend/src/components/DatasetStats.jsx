import React from 'react';
import { ImageIcon } from 'lucide-react';

const CLASS_COLORS = ['#6366f1', '#eab308', '#22c55e', '#f97316'];

export default function DatasetStats({ datasetStats, classNames }) {
  const stats = datasetStats;
  const names = classNames || ['Adenocarcinoma', 'Large Cell Carcinoma', 'Squamous Cell Carcinoma', 'Normal'];

  if (!stats) {
    return (
      <div className="bg-card border border-border p-8 text-center text-textSecondary">
        No dataset statistics available.
      </div>
    );
  }

  const splits = [
    { label: 'Train', key: 'train_images', color: '#6366f1', pct: Math.round((stats.train_images / stats.total_images) * 100) },
    { label: 'Val',   key: 'val_images',   color: '#eab308', pct: Math.round((stats.val_images   / stats.total_images) * 100) },
    { label: 'Test',  key: 'test_images',  color: '#22c55e', pct: Math.round((stats.test_images  / stats.total_images) * 100) },
  ];

  // Max value for bar scaling
  const perClassList = names.map((n, i) => stats.per_class?.[n] || {});
  const maxTotal = Math.max(...perClassList.map(c => (c.train || 0) + (c.val || 0) + (c.test || 0)), 1);

  return (
    <div className="space-y-4">
      {/* Summary cards */}
      <div className="grid grid-cols-4 gap-4">
        <div className="bg-card border border-border p-4 text-center">
          <ImageIcon className="w-5 h-5 text-textSecondary mx-auto mb-2" />
          <p className="text-2xl font-bold text-textPrimary">{stats.total_images.toLocaleString()}</p>
          <p className="text-xs text-textSecondary mt-1">Total Images</p>
        </div>
        {splits.map(s => (
          <div key={s.label} className="bg-card border border-border p-4 text-center">
            <div className="w-8 h-8 rounded-full mx-auto mb-2 flex items-center justify-center"
              style={{ background: `${s.color}22`, border: `1px solid ${s.color}` }}>
              <span className="text-xs font-bold" style={{ color: s.color }}>{s.pct}%</span>
            </div>
            <p className="text-2xl font-bold text-textPrimary">{stats[s.key].toLocaleString()}</p>
            <p className="text-xs text-textSecondary mt-1">{s.label} Images</p>
          </div>
        ))}
      </div>

      {/* Split donut placeholder + per-class bars */}
      <div className="grid grid-cols-2 gap-4">
        {/* Split breakdown */}
        <div className="bg-card border border-border p-5">
          <h3 className="text-textPrimary font-semibold mb-4">Dataset Split</h3>
          <div className="space-y-3">
            {splits.map(s => (
              <div key={s.label}>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-textSecondary">{s.label} set</span>
                  <span className="font-mono" style={{ color: s.color }}>
                    {stats[s.key].toLocaleString()} ({s.pct}%)
                  </span>
                </div>
                <div className="w-full bg-zinc-800 rounded-full h-2">
                  <div className="h-2 rounded-full transition-all duration-500"
                    style={{ width: `${s.pct}%`, background: s.color }} />
                </div>
              </div>
            ))}
          </div>

          <div className="mt-5 p-3 bg-background border border-border rounded">
            <p className="text-xs text-textSecondary">
              Lung CT scan dataset with <strong className="text-textPrimary">4 cancer types</strong>.
              Each hospital node trains on its local partition — raw images never leave the node.
            </p>
          </div>
        </div>

        {/* Per-class distribution */}
        <div className="bg-card border border-border p-5">
          <h3 className="text-textPrimary font-semibold mb-4">Per-Class Distribution</h3>
          <div className="space-y-4">
            {names.map((name, i) => {
              const cls = stats.per_class?.[name] || {};
              const total = (cls.train || 0) + (cls.val || 0) + (cls.test || 0);
              const trainW = ((cls.train || 0) / maxTotal) * 100;
              const valW   = ((cls.val   || 0) / maxTotal) * 100;
              const testW  = ((cls.test  || 0) / maxTotal) * 100;
              return (
                <div key={name}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-textPrimary font-medium">{name}</span>
                    <span className="text-textSecondary font-mono">{total} images</span>
                  </div>
                  <div className="flex h-3 rounded overflow-hidden gap-px">
                    <div style={{ width: `${trainW}%`, background: CLASS_COLORS[i], opacity: 0.9 }} />
                    <div style={{ width: `${valW}%`,   background: CLASS_COLORS[i], opacity: 0.5 }} />
                    <div style={{ width: `${testW}%`,  background: CLASS_COLORS[i], opacity: 0.3 }} />
                  </div>
                  <div className="flex gap-3 text-[10px] text-textSecondary mt-0.5">
                    <span>Train: {cls.train || 0}</span>
                    <span>Val: {cls.val || 0}</span>
                    <span>Test: {cls.test || 0}</span>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="flex gap-4 mt-4 text-[10px] text-textSecondary">
            <span className="flex items-center gap-1"><span className="w-3 h-2 rounded inline-block bg-zinc-400 opacity-90" />Train</span>
            <span className="flex items-center gap-1"><span className="w-3 h-2 rounded inline-block bg-zinc-400 opacity-50" />Val</span>
            <span className="flex items-center gap-1"><span className="w-3 h-2 rounded inline-block bg-zinc-400 opacity-30" />Test</span>
          </div>
        </div>
      </div>
    </div>
  );
}
