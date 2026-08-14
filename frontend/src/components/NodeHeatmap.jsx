import React from 'react';

export default function NodeHeatmap({ federated, fedAug }) {
  const rounds = federated?.round_metrics || [];
  const augRounds = fedAug?.round_metrics || [];
  const nodes = [1, 2, 3];

  const nodeLabels = {
    1: 'Hospital A',
    2: 'Hospital B',
    3: 'Hospital C',
  };

  // Count participation per node
  const countParticipation = (roundList) =>
    nodes.reduce((acc, n) => {
      acc[n] = roundList.filter(r => r.nodes?.includes(n)).length;
      return acc;
    }, {});

  const plainCounts = countParticipation(rounds);
  const augCounts = countParticipation(augRounds);

  const HeatCell = ({ active, accuracy, model }) => {
    const bg = active
      ? model === 'aug'
        ? `rgba(34, 197, 94, ${0.2 + (accuracy || 0) * 0.6})`
        : `rgba(234, 179, 8, ${0.2 + (accuracy || 0) * 0.6})`
      : 'rgba(39,39,42,0.4)';
    const border = active
      ? model === 'aug' ? '#22c55e' : '#eab308'
      : '#27272a';
    return (
      <div
        className="flex items-center justify-center rounded text-xs font-mono transition-all"
        style={{
          background: bg,
          border: `1px solid ${border}`,
          height: 32,
          color: active ? '#fff' : '#52525b',
        }}
      >
        {active ? `${((accuracy || 0) * 100).toFixed(0)}%` : '—'}
      </div>
    );
  };

  const renderGrid = (roundList, model) => (
    <div>
      {/* Header row */}
      <div className="grid gap-1 mb-1" style={{ gridTemplateColumns: `80px repeat(${roundList.length}, 1fr)` }}>
        <div className="text-xs text-textSecondary text-right pr-2 flex items-center justify-end">Node</div>
        {roundList.map(r => (
          <div key={r.round} className="text-center text-xs text-textSecondary">R{r.round}</div>
        ))}
      </div>
      {/* Node rows */}
      {nodes.map(n => (
        <div key={n} className="grid gap-1 mb-1" style={{ gridTemplateColumns: `80px repeat(${roundList.length}, 1fr)` }}>
          <div className="text-xs text-textPrimary pr-2 flex items-center justify-end">{nodeLabels[n]}</div>
          {roundList.map(r => (
            <HeatCell
              key={r.round}
              active={r.nodes?.includes(n)}
              accuracy={r.accuracy}
              model={model}
            />
          ))}
        </div>
      ))}
    </div>
  );

  const StatBadge = ({ label, value, color }) => (
    <div className="flex flex-col items-center">
      <span className="text-xs text-textSecondary">{label}</span>
      <span className={`text-lg font-bold ${color}`}>{value}</span>
    </div>
  );

  return (
    <div className="grid grid-cols-1 gap-4">
      {/* Plain FL Heatmap */}
      <div className="bg-card border border-border p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-textPrimary font-semibold">Node Participation Heatmap — Plain FL</h3>
            <p className="text-textSecondary text-xs mt-0.5">
              Which hospital nodes contributed to each federation round. Color intensity = test accuracy that round.
            </p>
          </div>
          <div className="flex gap-6">
            {nodes.map(n => (
              <StatBadge
                key={n}
                label={nodeLabels[n]}
                value={`${plainCounts[n]}/${rounds.length}`}
                color="text-yellow-400"
              />
            ))}
          </div>
        </div>
        {rounds.length > 0 ? renderGrid(rounds, 'plain') : (
          <p className="text-textSecondary text-sm">No round data available.</p>
        )}
        <div className="mt-3 flex items-center gap-4 text-xs text-textSecondary">
          <span>Legend:</span>
          <span className="flex items-center gap-1">
            <span className="w-4 h-4 rounded inline-block" style={{ background: 'rgba(234,179,8,0.6)', border: '1px solid #eab308' }} />
            Active node
          </span>
          <span className="flex items-center gap-1">
            <span className="w-4 h-4 rounded inline-block" style={{ background: 'rgba(39,39,42,0.4)', border: '1px solid #27272a' }} />
            Idle
          </span>
          <span className="ml-auto">Cell value = accuracy at end of that round</span>
        </div>
      </div>

      {/* Augmented FL Heatmap */}
      <div className="bg-card border border-border p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-textPrimary font-semibold">Node Participation Heatmap — FL + Augmented</h3>
            <p className="text-textSecondary text-xs mt-0.5">
              All 3 nodes participate in final round to aggregate the best global model.
            </p>
          </div>
          <div className="flex gap-6">
            {nodes.map(n => (
              <StatBadge
                key={n}
                label={nodeLabels[n]}
                value={`${augCounts[n]}/${augRounds.length}`}
                color="text-primary"
              />
            ))}
          </div>
        </div>
        {augRounds.length > 0 ? renderGrid(augRounds, 'aug') : (
          <p className="text-textSecondary text-sm">No round data available.</p>
        )}
      </div>
    </div>
  );
}
