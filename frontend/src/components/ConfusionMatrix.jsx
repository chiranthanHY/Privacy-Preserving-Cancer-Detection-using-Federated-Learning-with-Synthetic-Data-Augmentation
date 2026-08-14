import React, { useState } from 'react';

const COLORS = {
  diagonal: 'rgba(34, 197, 94, 0.85)',
  offDiag: 'rgba(239, 68, 68, 0.6)',
  zero: 'rgba(39, 39, 42, 0.3)',
};

export default function ConfusionMatrix({ confusionMatrices, classNames }) {
  const [selected, setSelected] = useState('federated_augmented');
  const labels = (classNames || ['Adenocarcinoma', 'Large Cell Carcinoma', 'Squamous Cell Carcinoma', 'Normal'])
    .map(n => n.replace('Carcinoma', 'Ca.'));

  const matrix = confusionMatrices?.[selected];
  const modelLabels = {
    centralized:         'Centralized',
    federated:           'Plain FL',
    federated_augmented: 'FL + Augmented',
  };

  const maxVal = matrix
    ? Math.max(...matrix.flat())
    : 1;

  const getTotalPerRow = (matrix, rowIdx) =>
    matrix[rowIdx]?.reduce((a, b) => a + b, 0) || 1;

  const precision = (matrix, col) => {
    if (!matrix) return 0;
    const tp = matrix[col]?.[col] || 0;
    const colTotal = matrix.reduce((s, row) => s + (row[col] || 0), 0);
    return colTotal ? ((tp / colTotal) * 100).toFixed(1) : '0.0';
  };

  const recall = (matrix, row) => {
    if (!matrix) return 0;
    const tp = matrix[row]?.[row] || 0;
    const rowTotal = getTotalPerRow(matrix, row);
    return rowTotal ? ((tp / rowTotal) * 100).toFixed(1) : '0.0';
  };

  const overallAcc = (matrix) => {
    if (!matrix) return 0;
    const correct = matrix.reduce((s, row, i) => s + (row[i] || 0), 0);
    const total = matrix.flat().reduce((a, b) => a + b, 0);
    return total ? ((correct / total) * 100).toFixed(1) : '0.0';
  };

  return (
    <div className="bg-card border border-border p-5">
      <div className="flex items-center justify-between mb-5">
        <div>
          <h3 className="text-textPrimary font-semibold">Confusion Matrix</h3>
          <p className="text-textSecondary text-xs mt-0.5">
            Predicted vs actual class. Green = correct, red = misclassified.
          </p>
        </div>
        <div className="flex gap-1 bg-background border border-border rounded p-1">
          {Object.entries(modelLabels).map(([key, label]) => (
            <button
              key={key}
              onClick={() => setSelected(key)}
              className={`px-3 py-1 text-xs rounded transition-colors font-medium ${
                selected === key
                  ? 'bg-zinc-700 text-white'
                  : 'text-textSecondary hover:text-textPrimary'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {matrix ? (
        <div className="flex gap-6 items-start">
          {/* Matrix grid */}
          <div className="flex-1">
            {/* Column headers */}
            <div className="flex">
              <div className="w-28 shrink-0" />
              {labels.map((l, j) => (
                <div key={j} className="flex-1 text-center text-[10px] text-textSecondary pb-2 leading-tight px-0.5">
                  {l}
                </div>
              ))}
              <div className="w-16 text-center text-[10px] text-primary pb-2">Recall</div>
            </div>

            {/* Rows */}
            {matrix.map((row, i) => (
              <div key={i} className="flex items-center mb-1">
                <div className="w-28 shrink-0 text-[10px] text-textSecondary text-right pr-3 leading-tight">
                  {labels[i]}
                </div>
                {row.map((val, j) => {
                  const isDiag = i === j;
                  const intensity = maxVal > 0 ? val / maxVal : 0;
                  const bg = isDiag
                    ? `rgba(34,197,94,${0.15 + intensity * 0.7})`
                    : val > 0
                      ? `rgba(239,68,68,${0.1 + intensity * 0.5})`
                      : 'rgba(39,39,42,0.2)';
                  return (
                    <div
                      key={j}
                      className="flex-1 flex flex-col items-center justify-center mx-0.5 rounded"
                      style={{ background: bg, minHeight: 44 }}
                    >
                      <span className={`text-sm font-bold ${isDiag ? 'text-green-400' : val > 0 ? 'text-red-400' : 'text-zinc-700'}`}>
                        {val}
                      </span>
                      <span className="text-[9px] text-zinc-500">
                        {((val / getTotalPerRow(matrix, i)) * 100).toFixed(0)}%
                      </span>
                    </div>
                  );
                })}
                <div className="w-16 text-center text-xs font-mono text-primary">
                  {recall(matrix, i)}%
                </div>
              </div>
            ))}

            {/* Precision row */}
            <div className="flex items-center mt-2 border-t border-border pt-2">
              <div className="w-28 shrink-0 text-[10px] text-indigo-400 text-right pr-3 font-medium">Precision</div>
              {labels.map((_, j) => (
                <div key={j} className="flex-1 text-center text-xs font-mono text-indigo-300 mx-0.5">
                  {precision(matrix, j)}%
                </div>
              ))}
              <div className="w-16 text-center text-xs font-bold text-yellow-400">
                {overallAcc(matrix)}%
              </div>
            </div>
          </div>

          {/* Side stats */}
          <div className="w-40 shrink-0 space-y-3">
            <div className="bg-background border border-border rounded p-3 text-center">
              <p className="text-xs text-textSecondary mb-1">Overall Accuracy</p>
              <p className="text-2xl font-bold text-yellow-400">{overallAcc(matrix)}%</p>
              <p className="text-xs text-textSecondary mt-1">{modelLabels[selected]}</p>
            </div>
            <div className="bg-background border border-border rounded p-3">
              <p className="text-xs text-textSecondary mb-2">Class Recall</p>
              {labels.map((l, i) => (
                <div key={i} className="flex justify-between text-xs mb-1">
                  <span className="text-textSecondary truncate">{l}</span>
                  <span className="text-primary font-mono ml-1">{recall(matrix, i)}%</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="text-center text-textSecondary py-12 text-sm">
          No confusion matrix data available for <span className="text-textPrimary">{modelLabels[selected]}</span>.
        </div>
      )}
    </div>
  );
}
