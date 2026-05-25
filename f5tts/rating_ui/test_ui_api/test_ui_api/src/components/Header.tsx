
import React from 'react';
import { Settings, Volume2 } from 'lucide-react';

interface HeaderProps {
  onOpenSettings: () => void;
  isSettingsOpen: boolean;
}

export const Header: React.FC<HeaderProps> = ({ onOpenSettings, isSettingsOpen }) => {
  return (
    <header className="header animate-fadeIn">
      <div className="header-content">
        <div className="logo">
          <Volume2 className="logo-icon" size={32} />
          <h1>FAQ Reader</h1>
        </div>
        <button 
          className={`settings-toggle ${isSettingsOpen ? 'active' : ''}`}
          onClick={onOpenSettings}
          title="TTS Settings"
        >
          <Settings size={24} />
        </button>
      </div>
      <style dangerouslySetInnerHTML={{ __html: `
        .header {
          padding: 2rem 1rem;
          margin-bottom: 2rem;
        }
        .header-content {
          max-width: 1200px;
          margin: 0 auto;
          display: flex;
          justify-content: space-between;
          align-items: center;
        }
        .logo {
          display: flex;
          align-items: center;
          gap: 1rem;
        }
        .logo-icon {
          color: var(--primary);
        }
        .logo h1 {
          font-size: 1.5rem;
          letter-spacing: -0.02em;
        }
        .settings-toggle {
          width: 48px;
          height: 48px;
          border-radius: var(--radius-md);
          display: flex;
          align-items: center;
          justify-content: center;
          background: var(--glass);
          border: 1px solid var(--glass-border);
          color: var(--text);
          transition: var(--transition);
        }
        .settings-toggle:hover, .settings-toggle.active {
          background: var(--primary);
          border-color: var(--primary);
          transform: rotate(45deg);
        }
      `}} />
    </header>
  );
};
