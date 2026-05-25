
export type TTSEngine = 'browser' | 'mms' | 'f5';

export interface TTSConfig {
  engine: TTSEngine;
  endpoint?: string;
  model?: string;
  rate: number;
  pitch: number;
  lang: 'en' | 'am';
}

class TTSService {
  private synth: SpeechSynthesis | null = null;
  private _audioCtx: AudioContext | null = null;
  private _audioSource: AudioBufferSourceNode | null = null;

  constructor() {
    if (typeof window !== 'undefined') {
      this.synth = window.speechSynthesis;
    }
  }

  async speak(text: string, config: TTSConfig): Promise<void> {
    this.stop();

    if (config.engine === 'browser') {
      return this.speakBrowser(text, config);
    } else if (config.engine === 'mms') {
      return this.speakMMS(text, config);
    } else if (config.engine === 'f5') {
      return this.speakF5(text, config);
    }
  }

  private speakBrowser(text: string, config: TTSConfig): Promise<void> {
    return new Promise((resolve, reject) => {
      if (!this.synth) return reject('Speech synthesis not supported');

      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = config.rate;
      utterance.pitch = config.pitch;
      utterance.lang = config.lang === 'en' ? 'en-US' : 'am-ET';

      const voices = this.synth.getVoices();
      const preferredVoice = voices.find(v => v.lang.startsWith(config.lang));
      if (preferredVoice) utterance.voice = preferredVoice;

      utterance.onend = () => resolve();
      utterance.onerror = (e) => reject(e);
      this.synth.speak(utterance);
    });
  }

  private async speakMMS(text: string, config: TTSConfig): Promise<void> {
    return this.speakRemote(text, config, {
      text,
      language: config.lang === 'am' ? 'amharic' : 'english',
      engine: 'mms',
    });
  }

  private async speakF5(text: string, config: TTSConfig): Promise<void> {
    return this.speakRemote(text, config, {
      text,
      language: config.lang === 'am' ? 'amharic' : 'english',
      model: config.model || 'epoch_10',
      engine: 'f5',
    });
  }

  private async speakRemote(_text: string, config: TTSConfig, payload: object): Promise<void> {
    // Create and resume AudioContext BEFORE any await so we're still inside the
    // user-gesture call stack — Chrome suspends contexts created after an await.
    const audioCtx = new AudioContext();
    this._audioCtx = audioCtx;
    await audioCtx.resume();

    const base = (config.endpoint || '').replace(/\/$/, '');
    let res: Response;
    try {
      res = await fetch(`${base}/synthesize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
    } catch (e) {
      audioCtx.close();
      if (this._audioCtx === audioCtx) this._audioCtx = null;
      throw new Error(`Network error: ${e}`);
    }

    if (!res.ok) {
      const detail = await res.text().catch(() => res.status.toString());
      audioCtx.close();
      if (this._audioCtx === audioCtx) this._audioCtx = null;
      throw new Error(`TTS API error ${res.status}: ${detail}`);
    }

    const arrayBuffer = await res.arrayBuffer();

    let audioBuffer: AudioBuffer;
    try {
      audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
    } catch (e) {
      audioCtx.close();
      if (this._audioCtx === audioCtx) this._audioCtx = null;
      throw new Error(`Failed to decode audio: ${e}`);
    }

    return new Promise<void>((resolve, reject) => {
      const source = audioCtx.createBufferSource();
      this._audioSource = source;
      source.buffer = audioBuffer;
      source.connect(audioCtx.destination);
      source.onended = () => {
        audioCtx.close();
        if (this._audioCtx === audioCtx) this._audioCtx = null;
        if (this._audioSource === source) this._audioSource = null;
        resolve();
      };
      source.addEventListener('error', (e) => reject(e));
      source.start(0);
    });
  }

  stop() {
    if (this.synth) this.synth.cancel();
    if (this._audioSource) {
      try { this._audioSource.stop(); } catch (_) { /* already stopped */ }
      this._audioSource = null;
    }
    if (this._audioCtx) {
      this._audioCtx.close();
      this._audioCtx = null;
    }
  }
}

export const ttsService = new TTSService();
