
import React from 'react';
import { Play, Volume2, Globe } from 'lucide-react';
import type { FaqQuestion } from '../data/faqs';
import { ttsService } from '../services/TTSService';
import type { TTSConfig } from '../services/TTSService';

interface FaqCardProps {
  faq: FaqQuestion;
  config: TTSConfig;
}

export const FaqCard: React.FC<FaqCardProps> = ({ faq, config }) => {
  const [playing, setPlaying] = React.useState<'en' | 'am' | null>(null);

  const handleSpeak = async (lang: 'en' | 'am') => {
    if (playing) {
      ttsService.stop();
      if (playing === lang) {
        setPlaying(null);
        return;
      }
    }

    setPlaying(lang);
    try {
      await ttsService.speak(lang === 'en' ? faq.en : faq.am, {
        ...config,
        lang
      });
    } catch (error) {
      console.error('Speech error:', error);
    } finally {
      setPlaying(null);
    }
  };

  return (
    <div className={`faq-card glass-panel animate-fadeIn ${playing ? 'is-playing' : ''}`}>
      <div className="faq-content">
        <div className="faq-item">
          <div className="faq-lang">
            <Globe size={14} />
            <span>English</span>
          </div>
          <p className="faq-text">{faq.en}</p>
          <button 
            className={`play-btn ${playing === 'en' ? 'playing' : ''}`}
            onClick={() => handleSpeak('en')}
          >
            {playing === 'en' ? <div className="audio-wave"><span></span><span></span><span></span></div> : <Play size={18} fill="currentColor" />}
          </button>
        </div>

        <div className="faq-divider"></div>

        <div className="faq-item amharic">
          <div className="faq-lang">
            <Volume2 size={14} />
            <span>Amharic</span>
          </div>
          <p className="faq-text">{faq.am}</p>
          <button 
            className={`play-btn ${playing === 'am' ? 'playing' : ''}`}
            onClick={() => handleSpeak('am')}
          >
            {playing === 'am' ? <div className="audio-wave"><span></span><span></span><span></span></div> : <Play size={18} fill="currentColor" />}
          </button>
        </div>
      </div>

      <style dangerouslySetInnerHTML={{ __html: `
        .faq-card {
          padding: 1.5rem;
          border-radius: var(--radius-lg);
          transition: var(--transition);
          position: relative;
          overflow: hidden;
        }
        .faq-card:hover {
          transform: translateY(-4px);
          border-color: var(--primary);
        }
        .faq-card.is-playing::before {
          content: '';
          position: absolute;
          inset: 0;
          background: linear-gradient(45deg, transparent, rgba(99, 102, 241, 0.05), transparent);
          animation: sweep 2s infinite linear;
        }
        @keyframes sweep {
          0% { transform: translateX(-100%); }
          100% { transform: translateX(100%); }
        }
        .faq-content {
          display: flex;
          flex-direction: column;
          gap: 1.25rem;
        }
        .faq-item {
          display: flex;
          flex-direction: column;
          gap: 0.5rem;
          position: relative;
        }
        .faq-lang {
          display: flex;
          align-items: center;
          gap: 0.5rem;
          font-size: 0.75rem;
          color: var(--text-muted);
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.05em;
        }
        .faq-text {
          font-size: 1rem;
          line-height: 1.6;
          color: var(--text);
          padding-right: 3rem;
        }
        .amharic .faq-text {
          font-family: 'Inter', sans-serif; /* Amharic fallback */
          font-size: 1.1rem;
        }
        .faq-divider {
          height: 1px;
          background: var(--glass-border);
        }
        .play-btn {
          position: absolute;
          right: 0;
          bottom: 0;
          width: 40px;
          height: 40px;
          border-radius: var(--radius-full);
          background: var(--glass);
          color: var(--primary);
          display: flex;
          align-items: center;
          justify-content: center;
          transition: var(--transition);
        }
        .play-btn:hover {
          background: var(--primary);
          color: white;
          transform: scale(1.1);
        }
        .play-btn.playing {
          background: var(--primary);
          color: white;
        }
        .audio-wave {
          display: flex;
          align-items: flex-end;
          gap: 2px;
          height: 14px;
        }
        .audio-wave span {
          width: 3px;
          background: white;
          border-radius: 1px;
          animation: wave 1s infinite ease-in-out;
        }
        .audio-wave span:nth-child(1) { height: 60%; animation-delay: 0.1s; }
        .audio-wave span:nth-child(2) { height: 100%; animation-delay: 0.2s; }
        .audio-wave span:nth-child(3) { height: 80%; animation-delay: 0.3s; }
        @keyframes wave {
          0%, 100% { transform: scaleY(1); }
          50% { transform: scaleY(0.5); }
        }
      `}} />
    </div>
  );
};
