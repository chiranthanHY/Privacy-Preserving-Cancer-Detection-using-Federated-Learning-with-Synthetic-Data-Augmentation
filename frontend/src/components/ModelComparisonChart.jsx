import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import { Bar } from 'react-chartjs-2';

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend);

export default function ModelComparisonChart({ models, classNames }) {
  const centralized = models?.centralized;
  const federated = models?.federated;
  const fedAug = models?.federated_augmented;

  const metrics = ['accuracy', 'precision', 'recall', 'f1'];
  const labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score'];

  const getValue = (model, key) => model ? round2(model[key] * 100) : 0;
  const round2 = (n) => Math.round(n * 100) / 100;

  const data = {
    labels,
    datasets: [
      {
        label: 'Centralized',
        data: metrics.map(m => getValue(centralized, m)),
        backgroundColor: 'rgba(99, 102, 241, 0.7)',
        borderColor: '#6366f1',
        borderWidth: 1,
      },
      {
        label: 'Plain FL (FedAvg)',
        data: metrics.map(m => getValue(federated, m)),
        backgroundColor: 'rgba(234, 179, 8, 0.7)',
        borderColor: '#eab308',
        borderWidth: 1,
      },
      {
        label: 'FL + Augmented',
        data: metrics.map(m => getValue(fedAug, m)),
        backgroundColor: 'rgba(34, 197, 94, 0.7)',
        borderColor: '#22c55e',
        borderWidth: 1,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        display: true,
        position: 'top',
        labels: { color: '#a1a1aa', font: { size: 11 }, boxWidth: 12, padding: 16 },
      },
      tooltip: {
        backgroundColor: '#111111',
        titleColor: '#fff',
        bodyColor: '#a1a1aa',
        borderColor: '#27272a',
        borderWidth: 1,
        callbacks: { label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)}%` },
      },
    },
    scales: {
      x: {
        grid: { display: false },
        ticks: { color: '#a1a1aa', font: { size: 11 } },
      },
      y: {
        min: 70,
        max: 100,
        grid: { color: '#27272a' },
        ticks: { color: '#a1a1aa', font: { size: 11 }, callback: v => `${v}%` },
      },
    },
  };

  // Per-class F1 comparison
  const perClassData = {
    labels: classNames || ['Adenocarcinoma', 'Large Cell', 'Squamous', 'Normal'],
    datasets: [
      {
        label: 'Centralized',
        data: centralized?.per_class
          ? Object.values(centralized.per_class).map(c => round2(c.f1 * 100))
          : [],
        backgroundColor: 'rgba(99, 102, 241, 0.7)',
        borderColor: '#6366f1',
        borderWidth: 1,
      },
      {
        label: 'FL + Augmented',
        data: fedAug?.per_class
          ? Object.values(fedAug.per_class).map(c => round2(c.f1 * 100))
          : [],
        backgroundColor: 'rgba(34, 197, 94, 0.7)',
        borderColor: '#22c55e',
        borderWidth: 1,
      },
    ],
  };

  const perClassOptions = {
    ...options,
    scales: {
      ...options.scales,
      y: { ...options.scales.y, min: 50 },
    },
  };

  return (
    <div className="grid grid-cols-2 gap-4">
      {/* Overall Metrics */}
      <div className="bg-card border border-border p-5 flex flex-col">
        <div className="mb-4">
          <h3 className="text-textPrimary font-semibold">Overall Metrics Comparison</h3>
          <p className="text-textSecondary text-xs mt-0.5">Accuracy, Precision, Recall, F1 across all 3 models</p>
        </div>
        <div className="flex-1 relative h-64">
          <Bar data={data} options={options} />
        </div>
      </div>

      {/* Per-Class F1 */}
      <div className="bg-card border border-border p-5 flex flex-col">
        <div className="mb-4">
          <h3 className="text-textPrimary font-semibold">Per-Class F1: Central vs FL+Aug</h3>
          <p className="text-textSecondary text-xs mt-0.5">F1 score for each cancer type</p>
        </div>
        <div className="flex-1 relative h-64">
          <Bar data={perClassData} options={perClassOptions} />
        </div>
      </div>

      {/* Summary Table */}
      <div className="col-span-2 bg-card border border-border p-5">
        <h3 className="text-textPrimary font-semibold mb-4">Model Summary Table</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left py-2 px-3 text-textSecondary font-medium">Metric</th>
                <th className="text-right py-2 px-3 text-indigo-400 font-medium">Centralized</th>
                <th className="text-right py-2 px-3 text-yellow-400 font-medium">Plain FL (FedAvg)</th>
                <th className="text-right py-2 px-3 text-primary font-medium">FL + Augmented</th>
                <th className="text-right py-2 px-3 text-textSecondary font-medium">Best Δ</th>
              </tr>
            </thead>
            <tbody>
              {metrics.map((m, i) => {
                const c = centralized ? round2(centralized[m] * 100) : '—';
                const f = federated ? round2(federated[m] * 100) : '—';
                const a = fedAug ? round2(fedAug[m] * 100) : '—';
                const delta = (typeof a === 'number' && typeof c === 'number')
                  ? `+${round2(a - c)}%` : '—';
                return (
                  <tr key={m} className="border-b border-border/50 hover:bg-zinc-900/30 transition-colors">
                    <td className="py-2.5 px-3 text-textPrimary">{labels[i]}</td>
                    <td className="py-2.5 px-3 text-right text-indigo-300">{typeof c === 'number' ? `${c}%` : c}</td>
                    <td className="py-2.5 px-3 text-right text-yellow-300">{typeof f === 'number' ? `${f}%` : f}</td>
                    <td className="py-2.5 px-3 text-right text-primary font-semibold">{typeof a === 'number' ? `${a}%` : a}</td>
                    <td className={`py-2.5 px-3 text-right text-xs font-medium ${delta.startsWith('+') ? 'text-primary' : 'text-red-400'}`}>{delta}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
