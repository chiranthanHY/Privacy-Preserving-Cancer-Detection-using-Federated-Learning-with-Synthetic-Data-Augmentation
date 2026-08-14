import React from 'react';
import { Clock, Cpu, Users } from 'lucide-react';

export default function RoundTable({ federated, fedAug }) {
  const rounds = federated?.round_metrics || [];
  const augRounds = fedAug?.round_metrics || [];

  return (
    <div className="grid grid-cols-2 gap-4">
      {/* Plain FL rounds */}
      <div className="bg-card border border-border p-5">
        <div className="flex items-center gap-2 mb-4">
          <h3 className="text-textPrimary font-semibold">Plain FL — Per-Round Results</h3>
          <span className="bg-yellow-500/10 text-yellow-400 text-xs px-2 py-0.5 rounded">FedAvg</span>
        </div>

        {/* Config row */}
        {federated && (
          <div className="flex gap-4 mb-4 text-xs text-textSecondary">
            <span className="flex items-center gap-1"><Users className="w-3 h-3" />{federated.num_rounds} rounds</span>
            <span className="flex items-center gap-1"><Cpu className="w-3 h-3" />3 nodes</span>
            <span className="flex items-center gap-1"><Clock className="w-3 h-3" />~393s total</span>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left py-2 text-textSecondary font-medium text-xs">Round</th>
                <th className="text-left py-2 text-textSecondary font-medium text-xs">Nodes</th>
                <th className="text-right py-2 text-textSecondary font-medium text-xs">Accuracy</th>
                <th className="text-right py-2 text-textSecondary font-medium text-xs">Loss</th>
                <th className="text-right py-2 text-textSecondary font-medium text-xs">Time (s)</th>
              </tr>
            </thead>
            <tbody>
              {rounds.map((r) => (
                <tr key={r.round} className="border-b border-border/40 hover:bg-zinc-900/30 transition-colors">
                  <td className="py-2 text-textSecondary text-xs">R{r.round}</td>
                  <td className="py-2 text-xs">
                    <div className="flex gap-1">
                      {[1, 2, 3].map(n => (
                        <span key={n}
                          className={`w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-bold ${
                            r.nodes?.includes(n)
                              ? 'bg-yellow-500/20 text-yellow-400'
                              : 'bg-zinc-800 text-zinc-600'
                          }`}>
                          {n}
                        </span>
                      ))}
                    </div>
                  </td>
                  <td className="py-2 text-right">
                    <span className="text-textPrimary font-mono text-xs">{(r.accuracy * 100).toFixed(1)}%</span>
                  </td>
                  <td className="py-2 text-right">
                    <span className="text-textSecondary font-mono text-xs">{r.loss.toFixed(4)}</span>
                  </td>
                  <td className="py-2 text-right text-textSecondary text-xs">{r.time_sec}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Augmented FL rounds */}
      <div className="bg-card border border-border p-5">
        <div className="flex items-center gap-2 mb-4">
          <h3 className="text-textPrimary font-semibold">FL + Augmented — Per-Round Results</h3>
          <span className="bg-primary/10 text-primary text-xs px-2 py-0.5 rounded">FedAvg+Aug</span>
        </div>

        {fedAug && (
          <div className="flex gap-4 mb-4 text-xs text-textSecondary">
            <span className="flex items-center gap-1"><Users className="w-3 h-3" />{fedAug.num_rounds} rounds</span>
            <span className="flex items-center gap-1"><Cpu className="w-3 h-3" />3 nodes</span>
            <span className="flex items-center gap-1"><Clock className="w-3 h-3" />~422s total</span>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left py-2 text-textSecondary font-medium text-xs">Round</th>
                <th className="text-left py-2 text-textSecondary font-medium text-xs">Nodes</th>
                <th className="text-right py-2 text-textSecondary font-medium text-xs">Accuracy</th>
                <th className="text-right py-2 text-textSecondary font-medium text-xs">Loss</th>
                <th className="text-right py-2 text-textSecondary font-medium text-xs">Time (s)</th>
              </tr>
            </thead>
            <tbody>
              {augRounds.map((r) => (
                <tr key={r.round} className="border-b border-border/40 hover:bg-zinc-900/30 transition-colors">
                  <td className="py-2 text-textSecondary text-xs">R{r.round}</td>
                  <td className="py-2 text-xs">
                    <div className="flex gap-1">
                      {[1, 2, 3].map(n => (
                        <span key={n}
                          className={`w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-bold ${
                            r.nodes?.includes(n)
                              ? 'bg-primary/20 text-primary'
                              : 'bg-zinc-800 text-zinc-600'
                          }`}>
                          {n}
                        </span>
                      ))}
                    </div>
                  </td>
                  <td className="py-2 text-right">
                    <span className="text-primary font-mono text-xs font-semibold">{(r.accuracy * 100).toFixed(1)}%</span>
                  </td>
                  <td className="py-2 text-right">
                    <span className="text-textSecondary font-mono text-xs">{r.loss.toFixed(4)}</span>
                  </td>
                  <td className="py-2 text-right text-textSecondary text-xs">{r.time_sec}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
