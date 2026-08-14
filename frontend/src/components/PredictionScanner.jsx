import React, { useState } from 'react';
import { UploadCloud, CheckCircle, AlertCircle, Loader2, ShieldCheck, Zap, Database, FileImage } from 'lucide-react';
import { predictScan } from '../api/client';

const SAMPLE_SCANS = [
  { file: '1_adenocarcinoma.png', label: 'Adenocarcinoma' },
  { file: '2_large_cell_carcinoma.png', label: 'Large Cell Carcinoma' },
  { file: '3_squamous_cell_carcinoma.png', label: 'Squamous Cell Carcinoma' },
  { file: '4_normal_healthy_lung.png', label: 'Normal Healthy Lung' },
];

export default function PredictionScanner() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [model, setModel] = useState('federated_augmented');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setPreview(URL.createObjectURL(selectedFile));
      setResult(null);
      setError(null);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile && (droppedFile.type.startsWith('image/') || droppedFile.name.match(/\.(png|jpg|jpeg|webp)$/i))) {
      setFile(droppedFile);
      setPreview(URL.createObjectURL(droppedFile));
      setResult(null);
      setError(null);
    }
  };

  const loadDemoScan = async (sampleFileName = '1_adenocarcinoma.png') => {
    try {
      setLoading(true);
      setError(null);
      const resp = await fetch(`http://localhost:8000/api/sample-scan?name=${sampleFileName}`);
      if (!resp.ok) throw new Error('Could not fetch sample CT scan from backend');
      const blob = await resp.blob();
      const demoFile = new File([blob], sampleFileName, { type: 'image/png' });
      setFile(demoFile);
      setPreview(URL.createObjectURL(demoFile));
      setResult(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleScan = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await predictScan(file, model);
      setResult(data);
    } catch (err) {
      setError(err.message || 'Analysis failed. Please check backend server.');
    } finally {
      setLoading(false);
    }
  };

  const predictedClass = result?.class_name || result?.prediction || 'Unknown';
  const confidencePct = result?.confidence != null ? (result.confidence * 100).toFixed(1) : '—';
  const inferenceMs = result?.inference_time_ms != null ? result.inference_time_ms.toFixed(1) : '—';

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6 w-full pb-16">
      <div>
        <h2 className="text-2xl font-bold text-textPrimary mb-1">CT Scan Classification</h2>
        <p className="text-textSecondary text-sm">
          Upload a chest CT scan image for instant diagnostic inference powered by privacy-preserving AI models.
        </p>
      </div>

      <div className="bg-card border border-border p-6 rounded-lg space-y-4">
        {!preview ? (
          <div className="space-y-4">
            <label 
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              className="w-full flex flex-col items-center justify-center h-56 border-2 border-dashed border-border hover:border-primary/50 hover:bg-zinc-900/40 transition-all cursor-pointer rounded-lg"
            >
              <UploadCloud className="w-10 h-10 text-primary mb-3" />
              <span className="text-textPrimary font-medium text-sm">Click to upload or drag & drop CT Scan</span>
              <span className="text-textSecondary text-xs mt-1">Supports PNG, JPEG, WEBP (Max 10MB)</span>
              <input type="file" className="hidden" accept="image/*" onChange={handleFileChange} />
            </label>

            <div className="pt-2 border-t border-border/60">
              <span className="text-xs font-semibold text-textSecondary uppercase tracking-wider block mb-2">
                Or Load Pre-packaged Medical Test Samples:
              </span>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                {SAMPLE_SCANS.map((s) => (
                  <button
                    key={s.file}
                    onClick={() => loadDemoScan(s.file)}
                    disabled={loading}
                    className="flex items-center gap-2 p-2.5 rounded border border-border bg-background hover:bg-zinc-800 text-left transition-colors disabled:opacity-50"
                  >
                    <FileImage className="w-4 h-4 text-primary shrink-0" />
                    <span className="text-xs text-textPrimary font-medium truncate">{s.label}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="w-full flex gap-6 items-center">
            <div className="w-56 h-56 relative border border-border bg-background rounded-md p-2 flex items-center justify-center shrink-0 overflow-hidden">
              <img src={preview} alt="CT Scan preview" className="max-w-full max-h-full object-contain rounded" />
              <button 
                onClick={() => { setPreview(null); setFile(null); setResult(null); setError(null); }}
                className="absolute top-2 right-2 bg-zinc-800 text-textSecondary hover:text-white rounded-full w-6 h-6 flex items-center justify-center text-xs border border-border"
                title="Remove image"
              >
                ✕
              </button>
            </div>

            <div className="flex-1 space-y-4">
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wider text-textSecondary mb-2">
                  Select AI Model Architecture
                </label>
                <div className="grid grid-cols-1 gap-2">
                  {[
                    { key: 'federated_augmented', name: 'Federated + GAN Augment', acc: '92.5%', badge: 'Best Performance', icon: Zap, color: 'border-primary/40 text-primary' },
                    { key: 'federated', name: 'Plain Federated (FedAvg)', acc: '89.0%', badge: 'Full Privacy', icon: ShieldCheck, color: 'border-yellow-500/40 text-yellow-400' },
                    { key: 'centralized', name: 'Centralized Baseline', acc: '88.0%', badge: 'Benchmark', icon: Database, color: 'border-indigo-500/40 text-indigo-400' },
                  ].map((m) => (
                    <button
                      key={m.key}
                      onClick={() => setModel(m.key)}
                      className={`flex items-center justify-between p-3 rounded border text-left transition-all ${
                        model === m.key
                          ? 'bg-zinc-900 border-primary shadow-sm'
                          : 'bg-background border-border hover:border-zinc-700'
                      }`}
                    >
                      <div className="flex items-center gap-2.5">
                        <m.icon className={`w-4 h-4 ${m.color.split(' ')[1]}`} />
                        <div>
                          <p className="text-xs font-semibold text-textPrimary">{m.name}</p>
                          <p className="text-[10px] text-textSecondary">Test Accuracy: {m.acc}</p>
                        </div>
                      </div>
                      <span className={`text-[10px] px-2 py-0.5 rounded border font-medium ${m.color}`}>
                        {m.badge}
                      </span>
                    </button>
                  ))}
                </div>
              </div>

              <button 
                onClick={handleScan}
                disabled={loading || !file}
                className="w-full bg-primary text-black font-semibold py-3 px-4 rounded hover:bg-emerald-400 transition-colors disabled:opacity-50 flex items-center justify-center text-sm shadow-md"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin mr-2" />
                    Running Neural Network Inference...
                  </>
                ) : (
                  'Run CT Diagnostics'
                )}
              </button>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="bg-red-950/30 border border-red-900/60 text-red-400 p-4 rounded-lg flex items-start gap-3">
          <AlertCircle className="w-5 h-5 mt-0.5 shrink-0 text-red-400" />
          <div>
            <h4 className="font-semibold text-sm">Diagnostic Error</h4>
            <p className="text-xs opacity-90 mt-0.5">{error}</p>
          </div>
        </div>
      )}

      {result && (
        <div className="bg-card border border-border p-6 rounded-lg space-y-5 animate-fadeIn">
          <div className="flex items-center justify-between border-b border-border pb-4">
            <div className="flex items-center gap-2.5">
              <CheckCircle className="w-6 h-6 text-primary" />
              <div>
                <h3 className="text-lg font-bold text-textPrimary">Diagnostic Result</h3>
                <p className="text-xs text-textSecondary">
                  Inference completed using <span className="text-textPrimary font-medium">{result.model_display_name || model}</span>
                </p>
              </div>
            </div>
            <div className="text-right">
              <span className="text-xs text-textSecondary block">Inference Speed</span>
              <span className="text-sm font-mono font-semibold text-textPrimary">{inferenceMs} ms</span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-6">
            {/* Predicted Class Card */}
            <div className="col-span-1 bg-background border border-border p-5 rounded-md flex flex-col justify-center items-center text-center">
              <span className="text-xs text-textSecondary uppercase tracking-wider font-semibold mb-2">Diagnosis</span>
              <h4 className="text-xl font-extrabold text-primary mb-2 leading-tight">{predictedClass}</h4>
              <div className="inline-flex items-center gap-1 bg-primary/10 text-primary border border-primary/30 px-3 py-1 rounded-full text-xs font-bold">
                {confidencePct}% Confidence
              </div>
            </div>

            {/* Probability Distribution */}
            <div className="col-span-2 bg-background border border-border p-5 rounded-md">
              <p className="text-xs font-semibold uppercase tracking-wider text-textSecondary mb-3">
                Class Probability Distribution
              </p>
              <div className="space-y-3">
                {result.probabilities && Object.entries(result.probabilities)
                  .sort((a, b) => b[1] - a[1])
                  .map(([cls, prob]) => {
                    const isTop = cls === predictedClass;
                    const pct = (prob * 100).toFixed(1);
                    return (
                      <div key={cls}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className={isTop ? 'text-primary font-bold' : 'text-textSecondary'}>
                            {cls}
                          </span>
                          <span className={isTop ? 'text-primary font-bold font-mono' : 'text-textSecondary font-mono'}>
                            {pct}%
                          </span>
                        </div>
                        <div className="w-full h-2 bg-zinc-800 rounded-full overflow-hidden">
                          <div 
                            className={`h-full rounded-full transition-all duration-500 ${isTop ? 'bg-primary' : 'bg-zinc-600'}`} 
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
