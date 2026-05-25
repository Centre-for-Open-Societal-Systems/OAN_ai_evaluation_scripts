
import React from 'react';
import { cropTypes, livestockTypes, cropFAQs, livestockFAQs } from '../data/faqs';
import { FaqCard } from './FaqCard';
import type { TTSConfig } from '../services/TTSService';

interface FaqExplorerProps {
  config: TTSConfig;
}

export const FaqExplorer: React.FC<FaqExplorerProps> = ({ config }) => {
  const [activeTab, setActiveTab] = React.useState<'crops' | 'livestock'>('crops');
  const [activeCategory, setActiveCategory] = React.useState(cropTypes[0].id);

  const categories = activeTab === 'crops' ? cropTypes : livestockTypes;
  const faqs = activeTab === 'crops' ? cropFAQs : livestockFAQs;
  const currentFaqs = faqs[activeCategory] || [];

  return (
    <div className="explorer">
      <div className="tab-switcher glass-panel">
        <button 
          className={activeTab === 'crops' ? 'active' : ''} 
          onClick={() => { setActiveTab('crops'); setActiveCategory(cropTypes[0].id); }}
        >
          Crops
        </button>
        <button 
          className={activeTab === 'livestock' ? 'active' : ''} 
          onClick={() => { setActiveTab('livestock'); setActiveCategory(livestockTypes[0].id); }}
        >
          Livestock
        </button>
      </div>

      <div className="category-scroll">
        {categories.map(cat => (
          <button
            key={cat.id}
            className={`category-chip ${activeCategory === cat.id ? 'active' : ''}`}
            onClick={() => setActiveCategory(cat.id)}
          >
            <span className="cat-en">{cat.name}</span>
            <span className="cat-am">{cat.nameAm}</span>
          </button>
        ))}
      </div>

      <div className="faq-grid">
        {currentFaqs.map((faq, index) => (
          <FaqCard key={index} faq={faq} config={config} />
        ))}
      </div>

      <style dangerouslySetInnerHTML={{ __html: `
        .explorer {
          max-width: 1200px;
          margin: 0 auto;
          padding: 0 1rem 4rem;
        }
        .tab-switcher {
          display: flex;
          padding: 0.5rem;
          border-radius: var(--radius-full);
          width: fit-content;
          margin: 0 auto 2rem;
          gap: 0.5rem;
        }
        .tab-switcher button {
          padding: 0.75rem 2rem;
          border-radius: var(--radius-full);
          font-weight: 600;
          color: var(--text-muted);
        }
        .tab-switcher button.active {
          background: var(--primary);
          color: white;
          box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
        }
        .category-scroll {
          display: flex;
          gap: 1rem;
          overflow-x: auto;
          padding-bottom: 1rem;
          margin-bottom: 2rem;
          scrollbar-width: none;
        }
        .category-scroll::-webkit-scrollbar { display: none; }
        
        .category-chip {
          display: flex;
          flex-direction: column;
          align-items: center;
          padding: 1rem 2rem;
          background: var(--glass);
          border: 1px solid var(--glass-border);
          border-radius: var(--radius-md);
          min-width: 140px;
          color: var(--text-muted);
        }
        .category-chip.active {
          background: var(--primary-light);
          border-color: var(--primary);
          color: var(--primary);
        }
        .cat-en { font-weight: 700; font-size: 1rem; }
        .cat-am { font-size: 0.875rem; opacity: 0.8; }
        
        .faq-grid {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(350px, 1fr));
          gap: 1.5rem;
        }
        @media (max-width: 768px) {
          .faq-grid { grid-template-columns: 1fr; }
        }
      `}} />
    </div>
  );
};
