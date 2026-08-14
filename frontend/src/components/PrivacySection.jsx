import React from 'react';
import { Shield, Lock, Database, GitMerge, Zap } from 'lucide-react';

export default function PrivacySection({ summary, trainingConfig, augInfo }) {
  const central = summary?.centralized_accuracy;
  const plain = summary?.federated_accuracy;
  const aug = summary?.augmented_accuracy;

  const gap = central && plain ? ((central - plain) * 100).toFixed(2) : null;
  const augGap = central && aug ? ((aug - central) * 100).toFixed(2) : null;

  const Bar = ({ value, max = 100, color }) => (
    <div className="w-full bg-zinc-800 rounded-full h-1.5 mt-1">
      <div
        className="h-1.5 rounded-full transition-all duration-700"
        style={{ width: `${(value / max) * 100}%`, background: color }}
      />
    </div>
  );

  return (
    <div className="space-y-4">
      {/* Privacy-Utility Tradeoff */}
      <div className="bg-card border border-border p-5">
        <div className="flex items-center gap-2 mb-4">
          <Shield className="w-5 h-5 text-primary" />
          <h3 className="text-textPrimary font-semibold">Privacy–Utility Tradeoff</h3>
        </div>
        <p className="text-textSecondary text-xs mb-5">
          Federated learning achieves strong accuracy <em>without raw data ever leaving hospital nodes</em>.
          The gap between centralized and FL accuracy is the cost of privacy.
          Synthetic data augmentation closes that gap.
        </p>

        <div className="space-y-4">
          {/* Centralized */}
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="flex items-center gap-1.5 text-indigo-300">
                <Database className="w-3 h-3" /> Centralized Baseline
              </span>
              <span className="text-indigo-300 font-mono">
                {central != null ? `${(central * 100).toFixed(2)}%` : '—'}
              </span>
            </div>
            <Bar value={central * 100} color="#6366f1" />
            <p className="text-[10px] text-textSecondary mt-1">All data pooled — maximum accuracy, zero privacy</p>
          </div>

          {/* Plain FL */}
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="flex items-center gap-1.5 text-yellow-300">
                <GitMerge className="w-3 h-3" /> Federated Learning (Plain)
              </span>
              <span className="text-yellow-300 font-mono">
                {plain != null ? `${(plain * 100).toFixed(2)}%` : '—'}
              </span>
            </div>
            <Bar value={plain * 100} color="#eab308" />
            <p className="text-[10px] text-textSecondary mt-1">
              No data sharing — full privacy. Gap vs centralized: {gap ? `${gap >= 0 ? '+' : ''}${gap}%` : '—'}
            </p>
          </div>

          {/* Augmented FL */}
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="flex items-center gap-1.5 text-primary">
                <Zap className="w-3 h-3" /> FL + Synthetic Augmentation
              </span>
              <span className="text-primary font-mono font-semibold">
                {aug != null ? `${(aug * 100).toFixed(2)}%` : '—'}
              </span>
            </div>
            <Bar value={aug * 100} color="#22c55e" />
            <p className="text-[10px] text-textSecondary mt-1">
              Privacy preserved + synthetic data closes the gap.
              {augGap ? ` ${augGap >= 0 ? '+' : ''}${augGap}% vs centralized ceiling.` : ''}
            </p>
          </div>
        </div>

        {/* Gap visualization */}
        {central && aug && (
          <div className="mt-5 p-3 bg-primary/5 border border-primary/20 rounded">
            <div className="flex items-center justify-between text-sm">
              <span className="text-textSecondary">Augmentation improvement over plain FL</span>
              <span className="text-primary font-bold text-lg">
                +{((aug - plain) * 100).toFixed(2)}%
              </span>
            </div>
            <div className="flex items-center justify-between text-sm mt-1">
              <span className="text-textSecondary">Accuracy vs centralized ceiling</span>
              <span className={`font-bold text-lg ${aug >= central ? 'text-primary' : 'text-yellow-400'}`}>
                {aug >= central ? '✓ Surpassed' : `${((aug - central) * 100).toFixed(2)}% gap`}
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Training Configuration */}
      {trainingConfig && (
        <div className="bg-card border border-border p-5">
          <div className="flex items-center gap-2 mb-4">
            <Lock className="w-5 h-5 text-indigo-400" />
            <h3 className="text-textPrimary font-semibold">FL Training Configuration</h3>
          </div>
          <div className="grid grid-cols-4 gap-3">
            {[
              { label: 'Strategy', value: trainingConfig.strategy },
              { label: 'Rounds', value: trainingConfig.num_rounds },
              { label: 'Nodes', value: trainingConfig.num_nodes },
              { label: 'Local Epochs', value: trainingConfig.local_epochs },
              { label: 'Batch Size', value: trainingConfig.batch_size },
              { label: 'Learning Rate', value: trainingConfig.learning_rate },
              { label: 'Init. Accuracy', value: `${trainingConfig.initial_accuracy}%` },
              { label: 'Total Time', value: `${(trainingConfig.total_time_sec / 60).toFixed(1)} min` },
            ].map(({ label, value }) => (
              <div key={label} className="bg-background border border-border rounded p-3">
                <p className="text-xs text-textSecondary mb-1">{label}</p>
                <p className="text-sm font-mono font-semibold text-textPrimary">{value}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Augmentation Info */}
      {augInfo && (
        <div className="bg-card border border-border p-5">
          <div className="flex items-center gap-2 mb-4">
            <Zap className="w-5 h-5 text-primary" />
            <h3 className="text-textPrimary font-semibold">Synthetic Data Augmentation</h3>
          </div>
          <div className="grid grid-cols-3 gap-4">
            <div className="text-center">
              <p className="text-3xl font-bold text-primary">{augInfo.gan_images_per_class}</p>
              <p className="text-xs text-textSecondary mt-1">GAN images per class</p>
            </div>
            <div className="text-center">
              <p className="text-3xl font-bold text-primary">{augInfo.total_synthetic_images}</p>
              <p className="text-xs text-textSecondary mt-1">Total synthetic images</p>
            </div>
            <div className="text-center">
              <p className="text-3xl font-bold text-primary">{(augInfo.augmentation_ratio * 100).toFixed(0)}%</p>
              <p className="text-xs text-textSecondary mt-1">Augmentation ratio</p>
            </div>
          </div>
          <p className="text-xs text-textSecondary mt-4">
            Synthetic CT scans generated via GAN are distributed across all hospital nodes,
            enabling better generalization without sharing real patient data.
          </p>
        </div>
      )}
    </div>
  );
}
