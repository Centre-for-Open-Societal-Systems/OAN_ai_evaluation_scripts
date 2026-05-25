
import React from 'react';
import { Header } from './components/Header';
import { SettingsPanel } from './components/SettingsPanel';
import { FaqExplorer } from './components/FaqExplorer';
import type { TTSConfig } from './services/TTSService';

const App: React.FC = () => {
  const [isSettingsOpen, setIsSettingsOpen] = React.useState(false);
  const [ttsConfig, setTtsConfig] = React.useState<TTSConfig>({
    engine: 'browser',
    rate: 1,
    pitch: 1,
    lang: 'en'
  });

  return (
    <div className="app">
      <div className="bg-blobs">
        <div className="blob blob-1"></div>
        <div className="blob blob-2"></div>
      </div>
      
      <Header 
        onOpenSettings={() => setIsSettingsOpen(true)} 
        isSettingsOpen={isSettingsOpen} 
      />
      
      <main>
        <FaqExplorer config={ttsConfig} />
      </main>

      <SettingsPanel 
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        config={ttsConfig}
        onChange={setTtsConfig}
      />

      <style dangerouslySetInnerHTML={{ __html: `
        .app {
          position: relative;
          min-height: 100vh;
          z-index: 1;
        }
        .bg-blobs {
          position: fixed;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          z-index: -1;
          overflow: hidden;
          opacity: 0.4;
          filter: blur(80px);
        }
        .blob {
          position: absolute;
          width: 600px;
          height: 600px;
          border-radius: 50%;
        }
        .blob-1 {
          top: -100px;
          right: -100px;
          background: #4f46e5;
        }
        .blob-2 {
          bottom: -200px;
          left: -100px;
          background: #7c3aed;
        }
        main {
          position: relative;
        }
      `}} />
    </div>
  );
};

export default App;
