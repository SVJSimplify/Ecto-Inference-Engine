import React, {useMemo, useState} from 'react';
import {Download, Copy, Check, FileCode2, FileTerminal} from 'lucide-react';
import {EngineConfig, GPU_PROFILES} from '../shared/ectoTypes';
import {
  downloadRustCrateZip,
  downloadSingleInstaller,
  generateFastPatchCommand,
  generateOneLineInstallerCommand,
  generateRustCrateFiles,
} from '../engine/rustExporter';

interface RustExporterViewProps {
  config: EngineConfig;
}

export const RustExporterView: React.FC<RustExporterViewProps> = ({config}) => {
  const [crateName, setCrateName] = useState('ecto');
  const [serverPort, setServerPort] = useState(7432);
  const [selectedPath, setSelectedPath] = useState('src/engine/gpu_profile.rs');
  const [copiedFile, setCopiedFile] = useState(false);
  const [copiedOneLine, setCopiedOneLine] = useState<'terminal' | 'notebook' | 'patch-terminal' | 'patch-notebook' | null>(null);
  const [isDownloading, setIsDownloading] = useState(false);

  const files = useMemo(
    () =>
      generateRustCrateFiles({
        crateName,
        serverPort,
        config,
      }),
    [crateName, serverPort, config]
  );

  const oneLineTerminal = useMemo(
    () => generateOneLineInstallerCommand({crateName, serverPort, config}, 'terminal'),
    [crateName, serverPort, config]
  );

  const oneLineNotebook = useMemo(
    () => generateOneLineInstallerCommand({crateName, serverPort, config}, 'notebook'),
    [crateName, serverPort, config]
  );

  const fastPatchTerminal = useMemo(
    () => generateFastPatchCommand({crateName, serverPort, config}, 'terminal'),
    [crateName, serverPort, config]
  );

  const fastPatchNotebook = useMemo(
    () => generateFastPatchCommand({crateName, serverPort, config}, 'notebook'),
    [crateName, serverPort, config]
  );

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];
  const gpuSpec = GPU_PROFILES[config.gpuProfile];

  const handleCopyFile = async () => {
    await navigator.clipboard.writeText(activeFile.content);
    setCopiedFile(true);
    window.setTimeout(() => setCopiedFile(false), 1800);
  };

  const handleDownload = async () => {
    setIsDownloading(true);
    try {
      await downloadRustCrateZip({crateName, serverPort, config});
    } finally {
      setIsDownloading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Export Controls */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <label htmlFor="crate-name" className="block text-xs font-medium text-slate-700 mb-1">
              Rust Binary / Crate Name
            </label>
            <input
              id="crate-name"
              type="text"
              value={crateName}
              onChange={(e) => setCrateName(e.target.value)}
              className="w-48 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-mono text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>

          <div>
            <label htmlFor="daemon-port" className="block text-xs font-medium text-slate-700 mb-1">
              Daemon Port
            </label>
            <input
              id="daemon-port"
              type="number"
              min={1024}
              max={65535}
              value={serverPort}
              onChange={(e) => setServerPort(Number(e.target.value) || 7432)}
              className="w-32 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-mono tabular-nums text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>

          <div className="text-xs text-slate-500 pb-2">
            <span>Target: {gpuSpec.label}</span>
            <span aria-hidden="true"> · </span>
            <span>VRAM {config.vramLimitGb} GB / RAM {config.ramLimitGb} GB</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => downloadSingleInstaller({crateName, serverPort, config})}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-900 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            <FileTerminal className="w-4 h-4 text-slate-700" aria-hidden="true" />
            <span>Single Installer (.sh)</span>
          </button>

          <button
            type="button"
            disabled={isDownloading}
            onClick={() => void handleDownload()}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2.5 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-4 h-4" aria-hidden="true" />
            <span>{isDownloading ? 'Packaging ZIP...' : 'Download Crate (.zip)'}</span>
          </button>
        </div>
      </section>

      {/* One-Line Zero-Download Installer */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Install on Any Machine With One Copy-Paste (No File Download Needed)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Self-contained command that installs Rust, Vulkan ICD, Diffusers/PEFT/hf_transfer/torchao/SageAttention, prompt cache, benchmarks, and Ecto with all speedups enabled on Linux, macOS, Kaggle, or Google Colab
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={async () => {
                await navigator.clipboard.writeText(oneLineTerminal);
                setCopiedOneLine('terminal');
                window.setTimeout(() => setCopiedOneLine(null), 1800);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              {copiedOneLine === 'terminal' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                  <span>Copied Terminal Command</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Terminal Command</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={async () => {
                await navigator.clipboard.writeText(oneLineNotebook);
                setCopiedOneLine('notebook');
                window.setTimeout(() => setCopiedOneLine(null), 1800);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
            >
              {copiedOneLine === 'notebook' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                  <span>Copied Kaggle / Colab Cell</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Kaggle / Colab Cell</span>
                </>
              )}
            </button>
          </div>
        </div>
        <div className="rounded-lg bg-slate-900 px-3.5 py-2.5 text-xs font-mono text-slate-200 truncate">
          {oneLineTerminal}
        </div>
      </section>

      {/* Fast 1-Second Runtime Patch */}
      <section className="bg-white border border-emerald-200 rounded-xl p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Ship Python &amp; Benchmark Fixes in 1 Second (No Reinstall / No Cargo Rebuild)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Updates only video_runner.py and bench scripts in ~/.ecto without touching apt, pip, or Rust. Run the Full Installer once first so your binary checks ~/.ecto/runtime/patch_video_runner.py.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={async () => {
                await navigator.clipboard.writeText(fastPatchTerminal);
                setCopiedOneLine('patch-terminal');
                window.setTimeout(() => setCopiedOneLine(null), 1800);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              {copiedOneLine === 'patch-terminal' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                  <span>Copied Fast Patch</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Fast Patch (Terminal)</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={async () => {
                await navigator.clipboard.writeText(fastPatchNotebook);
                setCopiedOneLine('patch-notebook');
                window.setTimeout(() => setCopiedOneLine(null), 1800);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-2 text-xs font-medium text-white hover:bg-emerald-800 whitespace-nowrap shrink-0"
            >
              {copiedOneLine === 'patch-notebook' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-200" aria-hidden="true" />
                  <span>Copied Notebook Patch</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Fast Patch (Kaggle / Colab)</span>
                </>
              )}
            </button>
          </div>
        </div>
        <div className="rounded-lg bg-slate-900 px-3.5 py-2.5 text-xs font-mono text-emerald-200 truncate">
          {fastPatchTerminal}
        </div>
      </section>

      {/* Source Explorer */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden grid grid-cols-1 lg:grid-cols-12">
        <div className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-slate-200 p-4 space-y-2">
          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
            <span className="text-xs font-semibold text-slate-900">Generated Workspace Files</span>
            <span className="text-xs font-mono tabular-nums text-slate-500">{files.length} files</span>
          </div>
          <div className="space-y-1">
            {files.map((file) => {
              const isSelected = file.path === activeFile.path;
              return (
                <button
                  key={file.path}
                  type="button"
                  onClick={() => setSelectedPath(file.path)}
                  className={`w-full text-left rounded-lg px-3 py-2 transition-colors ${
                    isSelected
                      ? 'bg-blue-50 text-blue-900'
                      : 'text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center gap-2 text-xs font-mono font-medium">
                    <FileCode2 className="w-3.5 h-3.5 shrink-0 opacity-70" aria-hidden="true" />
                    <span className="truncate">{file.path}</span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500 line-clamp-1">{file.summary}</p>
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-8 flex flex-col">
          <div className="flex items-center justify-between px-4 py-3 border-b border-slate-200 bg-slate-50">
            <div>
              <span className="text-xs font-mono font-semibold text-slate-900">
                {activeFile.path}
              </span>
              <span className="ml-2 text-xs text-slate-500">· {activeFile.summary}</span>
            </div>
            <button
              type="button"
              onClick={() => void handleCopyFile()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              {copiedFile ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy File</span>
                </>
              )}
            </button>
          </div>
          <pre className="flex-1 max-h-[540px] overflow-auto bg-slate-900 p-4 text-xs font-mono text-slate-100 leading-relaxed">
            {activeFile.content}
          </pre>
        </div>
      </section>
    </div>
  );
};
