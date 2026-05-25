
import React from 'react';
import { X, Sliders, Server, Cpu } from 'lucide-react';
import type { TTSConfig, TTSEngine } from '../services/TTSService';

interface SettingsPanelProps {
  config: TTSConfig;
  onChange: (config: TTSConfig) => void;
  onClose: () => void;
  isOpen: boolean;
}

export const SettingsPanel: React.FC<SettingsPanelProps> = ({ config, onChange, onClose, isOpen }) => {
  if (!isOpen) return null;

  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value } = e.target;
    onChange({
      ...config,
      [name]: name === 'rate' || name === 'pitch' ? parseFloat(value) : value
    });
  };

  return (
    <div className="settings-overlay" onClick={onClose}>
      <div className="settings-panel glass-panel" onClick={e => e.stopPropagation()}>
        <div className="settings-header">
          <div className="settings-title">
            <Sliders size={20} />
            <h2>TTS Configuration</h2>
          </div>
          <button onClick={onClose} className="close-btn"><X size={24} /></button>
        </div>

        <div className="settings-content">
          <div className="setting-group">
            <label>TTS Engine</label>
            <div className="engine-grid">
              {(['browser', 'mms', 'f5'] as TTSEngine[]).map(engine => (
                <button
                  key={engine}
                  className={`engine-card ${config.engine === engine ? 'active' : ''}`}
                  onClick={() => onChange({ ...config, engine })}
                >
                  {engine === 'browser' && <Cpu size={20} />}
                  {engine !== 'browser' && <Server size={20} />}
                  <span>{engine.toUpperCase()}</span>
                </button>
              ))}
            </div>
          </div>

          {config.engine !== 'browser' && (
            <div className="setting-group animate-fadeIn">
              <label>Endpoint URL</label>
              <input
                type="text"
                name="endpoint"
                value={config.endpoint || ''}
                onChange={handleChange}
                placeholder="Leave blank to use this server"
                className="glass-input"
              />
            </div>
          )}

          {config.engine === 'f5' && (
            <div className="setting-group animate-fadeIn">
              <label>Checkpoint</label>
              <select
                name="model"
                value={config.model || 'epoch_10'}
                onChange={handleChange}
                className="glass-input"
              >
                <option value="epoch_10">epoch_10 (run1)</option>
                <option value="epoch_5">epoch_5 (run3)</option>
              </select>
            </div>
          )}

          <div className="settings-row">
            <div className="setting-group">
              <label>Rate ({config.rate})</label>
              <input
                type="range"
                name="rate"
                min="0.5"
                max="2"
                step="0.1"
                value={config.rate}
                onChange={handleChange}
              />
            </div>
            <div className="setting-group">
              <label>Pitch ({config.pitch})</label>
              <input
                type="range"
                name="pitch"
                min="0"
                max="2"
                step="0.1"
                value={config.pitch}
                onChange={handleChange}
              />
            </div>
          </div>
        </div>
      </div>

      <style dangerouslySetInnerHTML={{ __html: `
        .settings-overlay {
          position: fixed;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background: rgba(0, 0, 0, 0.6);
          backdrop-filter: blur(4px);
          z-index: 1000;
          display: flex;
          justify-content: flex-end;
        }
        .settings-panel {
          width: 100%;
          max-width: 400px;
          height: 100%;
          padding: 2rem;
          border-left: 1px solid var(--glass-border);
          animation: slideIn 0.3s ease-out;
        }
        @keyframes slideIn {
          from { transform: translateX(100%); }
          to { transform: translateX(0); }
        }
        .settings-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 2rem;
        }
        .settings-title {
          display: flex;
          align-items: center;
          gap: 0.75rem;
          color: var(--primary);
        }
        .close-btn {
          color: var(--text-muted);
        }
        .close-btn:hover {
          color: var(--text);
        }
        .setting-group {
          margin-bottom: 1.5rem;
        }
        .setting-group label {
          display: block;
          font-size: 0.875rem;
          color: var(--text-muted);
          margin-bottom: 0.5rem;
        }
        .engine-grid {
          display: grid;
          grid-template-columns: repeat(3, 1/3fr);
          gap: 0.75rem;
        }
        .engine-card {
          padding: 1rem 0.5rem;
          border-radius: var(--radius-md);
          background: var(--glass);
          border: 1px solid var(--glass-border);
          color: var(--text-muted);
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 0.5rem;
          font-size: 0.75rem;
          font-weight: 600;
        }
        .engine-card.active {
          background: var(--primary);
          border-color: var(--primary);
          color: white;
        }
        .glass-input {
          width: 100%;
          padding: 0.75rem;
          background: var(--glass);
          border: 1px solid var(--glass-border);
          border-radius: var(--radius-sm);
          color: var(--text);
          outline: none;
        }
        .glass-input:focus {
          border-color: var(--primary);
        }
        .settings-row {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 1rem;
        }
        input[type="range"] {
          width: 100%;
          accent-color: var(--primary);
        }
      `}} />
    </div>
  );
};
