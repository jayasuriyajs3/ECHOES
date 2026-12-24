import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, Volume2 } from 'lucide-react';

interface Props {
  file: File;
  audioUrl: string;
}

export const AudioWaveformPreview: React.FC<Props> = ({ file, audioUrl }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);

  const [peaks, setPeaks] = useState<number[]>([]);
  const [decodeInfo, setDecodeInfo] = useState<{ duration: number; sampleRate: number; channels: number } | null>(null);
  const [decodeError, setDecodeError] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setPeaks([]);
    setDecodeInfo(null);
    setDecodeError(false);
    setPlaying(false);
    setCurrentTime(0);

    const decode = async () => {
      try {
        const buf = await file.arrayBuffer();
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(buf.slice(0));
        if (cancelled) {
          await ctx.close();
          return;
        }
        const channel = decoded.getChannelData(0);
        const bars = 72;
        const step = Math.max(1, Math.floor(channel.length / bars));
        const sampled: number[] = [];
        let maxPeak = 0.001;
        for (let i = 0; i < bars; i++) {
          let sum = 0;
          const start = i * step;
          const end = Math.min(channel.length, start + step);
          for (let j = start; j < end; j++) {
            sum += Math.abs(channel[j]);
          }
          const avg = sum / Math.max(1, end - start);
          if (avg > maxPeak) maxPeak = avg;
          sampled.push(avg);
        }
        setPeaks(sampled.map((v) => Math.max(0.08, v / maxPeak)));
        setDecodeInfo({
          duration: decoded.duration,
          sampleRate: decoded.sampleRate,
          channels: decoded.numberOfChannels,
        });
        setDuration(decoded.duration);
        await ctx.close();
      } catch {
        if (!cancelled) {
          setDecodeError(true);
        }
      }
    };

    void decode();
    return () => {
      cancelled = true;
    };
  }, [file]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || peaks.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    const progress = duration > 0 ? currentTime / duration : 0;
    const barW = width / peaks.length;
    const gap = Math.max(1.5, barW * 0.28);

    peaks.forEach((amp, i) => {
      const barH = Math.max(4, amp * (height - 10));
      const x = i * barW + gap / 2;
      const y = (height - barH) / 2;
      const ratio = (i + 0.5) / peaks.length;
      ctx.fillStyle = ratio <= progress ? '#1B5E3F' : '#B7DBC8';
      ctx.beginPath();
      ctx.roundRect(x, y, Math.max(2, barW - gap), barH, 2);
      ctx.fill();
    });
  }, [peaks, currentTime, duration]);

  const togglePlay = () => {
    const el = audioElRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play();
      setPlaying(true);
    } else {
      el.pause();
      setPlaying(false);
    }
  };

  const handleSeek = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const el = audioElRef.current;
    const canvas = canvasRef.current;
    if (!el || !canvas || !duration) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    el.currentTime = frac * duration;
    setCurrentTime(el.currentTime);
  };

  const fmtTime = (sec: number) => {
    if (!Number.isFinite(sec)) return '0:00';
    const mins = Math.floor(sec / 60);
    const rem = Math.floor(sec % 60);
    return `${mins}:${rem.toString().padStart(2, '0')}`;
  };

  return (
    <div
      className="w-full space-y-2.5 rounded-xl border border-[#DCE2D8] bg-white p-3 text-left"
      onClick={(e) => e.stopPropagation()}
    >
      <audio
        ref={audioElRef}
        src={audioUrl}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => {
          if (e.currentTarget.duration && !decodeInfo) {
            setDuration(e.currentTarget.duration);
          }
        }}
        onEnded={() => setPlaying(false)}
        className="hidden"
      />

      {!decodeError && peaks.length > 0 ? (
        <>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={togglePlay}
              aria-label={playing ? 'Pause recording preview' : 'Play recording preview'}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#1B5E3F] text-white shadow-2xs transition hover:bg-[#154A31]"
            >
              {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
            </button>
            <canvas
              ref={canvasRef}
              width={480}
              height={64}
              onClick={handleSeek}
              className="h-14 min-w-0 flex-1 cursor-pointer rounded-lg bg-[#F6F7F4]"
              title="Click waveform to seek"
            />
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#516256]">
            <span className="font-mono-code">
              {fmtTime(currentTime)} / {fmtTime(duration)}
            </span>
            {decodeInfo && (
              <span className="font-mono-code flex items-center gap-1 text-[#1B5E3F]">
                <Volume2 className="h-3 w-3" />
                {(decodeInfo.sampleRate / 1000).toFixed(1)} kHz &bull; {decodeInfo.channels}ch
              </span>
            )}
          </div>
        </>
      ) : (
        <audio controls src={audioUrl} className="w-full" />
      )}

      <div className="font-mono-code truncate text-[11px] text-[#6B7B70]">
        {file.name} ({(file.size / 1024).toFixed(1)} KB)
      </div>
    </div>
  );
};
