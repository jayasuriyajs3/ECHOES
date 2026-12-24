import React, { useEffect, useState } from 'react';
import {
  Camera,
  Loader2,
  MapPin,
  Mic,
  Sparkles,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import {
  EchoesApiError,
  predictAudioOnly,
  predictImageOnly,
  submitInvestigation,
} from '../lib/api';
import { InvestigationData, ModalityPrediction, OpenSetDecision } from '../types/api';
import { AudioWaveformPreview } from '../components/AudioWaveformPreview';
import { EcologicalMap } from '../components/EcologicalMap';
import { AssessmentBadge, ErrorBanner, QualityBadge } from '../components/Badges';
import { InvestigationDetailView } from '../components/InvestigationDetailView';

interface Props {
  onObservationSaved: () => void;
}

export const InvestigatePage: React.FC<Props> = ({ onObservationSaved }) => {
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [audioPreviewUrl, setAudioPreviewUrl] = useState<string | null>(null);

  const [latitude, setLatitude] = useState('11.412');
  const [longitude, setLongitude] = useState('76.695');
  const [locationName, setLocationName] = useState('Nilgiris Field Site');
  const [observationTimestamp, setObservationTimestamp] = useState('');
  const [userNotes, setUserNotes] = useState('');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InvestigationData | null>(null);
  const [quickStatelessResult, setQuickStatelessResult] = useState<{
    prediction: ModalityPrediction;
    open_set: OpenSetDecision;
  } | null>(null);

  useEffect(() => {
    if (!imageFile) {
      setImagePreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(imageFile);
    setImagePreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [imageFile]);

  useEffect(() => {
    if (!audioFile) {
      setAudioPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(audioFile);
    setAudioPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [audioFile]);

  const validateBeforeSubmit = (): string | null => {
    if (!imageFile && !audioFile) {
      return 'Upload at least one image (.jpg/.jpeg/.png) or audio (.wav/.ogg/.mp3) file to investigate.';
    }
    const hasLat = latitude.trim().length > 0;
    const hasLon = longitude.trim().length > 0;
    if (hasLat !== hasLon) {
      return 'Provide both latitude and longitude together, or leave both blank.';
    }
    if (hasLat && hasLon) {
      const latNum = Number(latitude);
      const lonNum = Number(longitude);
      if (Number.isNaN(latNum) || latNum < -90 || latNum > 90) {
        return 'Latitude must be a valid number between -90 and 90.';
      }
      if (Number.isNaN(lonNum) || lonNum < -180 || lonNum > 180) {
        return 'Longitude must be a valid number between -180 and 180.';
      }
    }
    return null;
  };

  const handleInvestigate = async (e: React.FormEvent) => {
    e.preventDefault();
    const validationErr = validateBeforeSubmit();
    if (validationErr) {
      setError(validationErr);
      return;
    }
    setError(null);
    setQuickStatelessResult(null);
    setLoading(true);
    try {
      const data = await submitInvestigation({
        imageFile,
        audioFile,
        latitude,
        longitude,
        locationName,
        observationTimestamp,
        userNotes,
      });
      setResult(data);
      onObservationSaved();
    } catch (err) {
      setError(err instanceof EchoesApiError ? err.message : 'Investigation request failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleQuickPredict = async (mode: 'image' | 'audio') => {
    setError(null);
    setResult(null);
    setQuickStatelessResult(null);
    setLoading(true);
    try {
      if (mode === 'image' && imageFile) {
        setQuickStatelessResult(await predictImageOnly(imageFile));
      } else if (mode === 'audio' && audioFile) {
        setQuickStatelessResult(await predictAudioOnly(audioFile));
      }
    } catch (err) {
      setError(err instanceof EchoesApiError ? err.message : 'Stateless prediction failed.');
    } finally {
      setLoading(false);
    }
  };

  const inferredMode =
    imageFile && audioFile
      ? 'Multimodal Investigation (Image + Audio + Ecology)'
      : imageFile
      ? 'Image-Only Investigation (+ Ecology)'
      : audioFile
      ? 'Audio-Only Investigation (+ Ecology)'
      : 'Awaiting Media Upload';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-serif-display text-2xl font-semibold text-[#16241B] sm:text-3xl">
            Wildlife Observation Investigation
          </h1>
          <p className="mt-1 text-sm text-[#516256]">
            Upload field photographs and/or acoustic recordings for calibrated closed-set recognition, open-set novelty
            detection, and GBIF ecological plausibility verification.
          </p>
        </div>
        <span className="rounded-full border border-[#B7DBC8] bg-[#E6F2EC] px-3 py-1 text-xs font-medium text-[#1B5E3F]">
          {inferredMode}
        </span>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      <form onSubmit={handleInvestigate} className="space-y-5">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Image Dropzone */}
          <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
                <Camera className="h-4 w-4 text-[#1B5E3F]" />
                <span>Field Image (Optional)</span>
              </div>
              {imageFile && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleQuickPredict('image')}
                    disabled={loading}
                    className="rounded-md border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-1 text-[11px] font-medium text-[#16241B] hover:bg-[#EFF2EC]"
                  >
                    Quick Image Screen
                  </button>
                  <button
                    type="button"
                    onClick={() => setImageFile(null)}
                    aria-label="Remove image"
                    className="rounded-md p-1 text-[#6B7B70] hover:bg-[#FEE2E2] hover:text-[#991B1B]"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              )}
            </div>

            <label className="mt-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-[#C7D2C3] bg-[#FAFBF9] p-5 text-center transition hover:border-[#1B5E3F] hover:bg-[#F3F8F5]">
              <input
                data-testid="image-file-input"
                type="file"
                accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                className="sr-only"
                onChange={(e) => {
                  setImageFile(e.target.files?.[0] || null);
                  e.target.value = '';
                }}
              />
              {imagePreviewUrl ? (
                <div className="w-full space-y-2">
                  <img
                    src={imagePreviewUrl}
                    alt="Uploaded bird observation preview"
                    className="mx-auto max-h-52 rounded-lg object-contain shadow-2xs"
                  />
                  <div className="font-mono-code text-xs text-[#516256]">
                    {imageFile?.name} ({((imageFile?.size || 0) / 1024).toFixed(1)} KB)
                  </div>
                </div>
              ) : (
                <>
                  <UploadCloud className="h-7 w-7 text-[#1B5E3F]" />
                  <p className="mt-2 text-sm font-medium text-[#16241B]">Choose JPG, JPEG, or PNG image</p>
                  <p className="mt-0.5 text-xs text-[#6B7B70]">Max 25 MB · Deleted automatically after processing</p>
                </>
              )}
            </label>
          </div>

          {/* Audio Dropzone */}
          <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
                <Mic className="h-4 w-4 text-[#1B5E3F]" />
                <span>Acoustic Recording (Optional)</span>
              </div>
              {audioFile && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleQuickPredict('audio')}
                    disabled={loading}
                    className="rounded-md border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-1 text-[11px] font-medium text-[#16241B] hover:bg-[#EFF2EC]"
                  >
                    Quick Audio Screen
                  </button>
                  <button
                    type="button"
                    onClick={() => setAudioFile(null)}
                    aria-label="Remove audio"
                    className="rounded-md p-1 text-[#6B7B70] hover:bg-[#FEE2E2] hover:text-[#991B1B]"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              )}
            </div>

            <label className="mt-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-[#C7D2C3] bg-[#FAFBF9] p-5 text-center transition hover:border-[#1B5E3F] hover:bg-[#F3F8F5]">
              <input
                data-testid="audio-file-input"
                type="file"
                accept=".wav,.ogg,.mp3,audio/wav,audio/ogg,audio/mpeg"
                className="sr-only"
                onChange={(e) => {
                  setAudioFile(e.target.files?.[0] || null);
                  e.target.value = '';
                }}
              />
              {audioFile && audioPreviewUrl ? (
                <AudioWaveformPreview file={audioFile} audioUrl={audioPreviewUrl} />
              ) : (
                <>
                  <UploadCloud className="h-7 w-7 text-[#1B5E3F]" />
                  <p className="mt-2 text-sm font-medium text-[#16241B]">Choose WAV, OGG, or MP3 recording</p>
                  <p className="mt-0.5 text-xs text-[#6B7B70]">
                    Resampled to 32 kHz mono MIL bags · Max 600s / 25 MB
                  </p>
                </>
              )}
            </label>
          </div>
        </div>

        {/* Ecological Context & Metadata */}
        <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
              <MapPin className="h-4 w-4 text-[#1B5E3F]" />
              <span>Spatial & Field Context (Optional)</span>
            </div>
            <div className="flex flex-wrap gap-1.5 text-[11px]">
              <button
                type="button"
                onClick={() => {
                  setLatitude('11.412');
                  setLongitude('76.695');
                  setLocationName('Coonoor Ridge, Nilgiris');
                }}
                className="rounded-md border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-1 text-[#16241B] hover:bg-[#EFF2EC]"
              >
                Preset: Nilgiris Core
              </button>
              <button
                type="button"
                onClick={() => {
                  setLatitude('11.09');
                  setLongitude('76.44');
                  setLocationName('Silent Valley NP, Western Ghats');
                }}
                className="rounded-md border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-1 text-[#16241B] hover:bg-[#EFF2EC]"
              >
                Preset: Silent Valley
              </button>
              <button
                type="button"
                onClick={() => {
                  setLatitude('');
                  setLongitude('');
                  setLocationName('');
                }}
                className="rounded-md border border-[#DCE2D8] bg-white px-2.5 py-1 text-[#6B7B70] hover:bg-[#F6F7F4]"
              >
                Clear Coords
              </button>
            </div>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <div>
              <label className="mb-1 block text-xs font-medium text-[#516256]" htmlFor="lat-input">
                Latitude
              </label>
              <input
                id="lat-input"
                type="text"
                placeholder="e.g. 11.412"
                value={latitude}
                onChange={(e) => setLatitude(e.target.value)}
                className="font-mono-code w-full rounded-lg border border-[#DCE2D8] bg-[#FAFBF9] px-3 py-2 text-xs text-[#16241B] focus:border-[#1B5E3F] focus:bg-white focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#516256]" htmlFor="lon-input">
                Longitude
              </label>
              <input
                id="lon-input"
                type="text"
                placeholder="e.g. 76.695"
                value={longitude}
                onChange={(e) => setLongitude(e.target.value)}
                className="font-mono-code w-full rounded-lg border border-[#DCE2D8] bg-[#FAFBF9] px-3 py-2 text-xs text-[#16241B] focus:border-[#1B5E3F] focus:bg-white focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#516256]" htmlFor="loc-input">
                Location Name
              </label>
              <input
                id="loc-input"
                type="text"
                placeholder="e.g. Mudumalai Transect 4"
                value={locationName}
                onChange={(e) => setLocationName(e.target.value)}
                className="w-full rounded-lg border border-[#DCE2D8] bg-[#FAFBF9] px-3 py-2 text-xs text-[#16241B] focus:border-[#1B5E3F] focus:bg-white focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#516256]" htmlFor="ts-input">
                Timestamp (ISO)
              </label>
              <input
                id="ts-input"
                type="text"
                placeholder="YYYY-MM-DDTHH:MM:SSZ"
                value={observationTimestamp}
                onChange={(e) => setObservationTimestamp(e.target.value)}
                className="font-mono-code w-full rounded-lg border border-[#DCE2D8] bg-[#FAFBF9] px-3 py-2 text-xs text-[#16241B] focus:border-[#1B5E3F] focus:bg-white focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#516256]" htmlFor="notes-input">
                Field Notes
              </label>
              <input
                id="notes-input"
                type="text"
                placeholder="Canopy height, weather..."
                value={userNotes}
                onChange={(e) => setUserNotes(e.target.value)}
                className="w-full rounded-lg border border-[#DCE2D8] bg-[#FAFBF9] px-3 py-2 text-xs text-[#16241B] focus:border-[#1B5E3F] focus:bg-white focus:outline-none"
              />
            </div>
          </div>

          <div className="mt-4">
            <EcologicalMap
              latitude={latitude}
              longitude={longitude}
              interactive
              onSelectLocation={(latVal, lonVal, label) => {
                setLatitude(latVal);
                setLongitude(lonVal);
                if (label) {
                  setLocationName(label);
                }
              }}
            />
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#EDF1EA] pt-4">
            <div className="flex flex-wrap items-center gap-3">
              <p className="text-xs text-[#6B7B70]">
                Stored strictly inside your private browser session (<code>X-Echoes-Session</code>).
              </p>
              {(imageFile || audioFile) && (
                <button
                  type="button"
                  onClick={() => {
                    setImageFile(null);
                    setAudioFile(null);
                  }}
                  className="text-xs font-medium text-[#6B7B70] underline hover:text-[#16241B]"
                >
                  Clear Media
                </button>
              )}
            </div>
            <button
              type="submit"
              disabled={loading || (!imageFile && !audioFile)}
              className="inline-flex items-center gap-2 rounded-xl bg-[#1B5E3F] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#154A31] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              {loading ? 'Running Investigation Pipeline...' : 'Run Full Investigation'}
            </button>
          </div>
        </div>
      </form>

      {/* Quick Stateless Result */}
      {quickStatelessResult && (
        <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#516256]">
                Stateless Unimodal Screening ({quickStatelessResult.prediction.modality})
              </span>
              <h3 className="font-serif-display text-xl font-semibold text-[#16241B]">
                {quickStatelessResult.prediction.common_name}{' '}
                <span className="text-sm font-normal italic text-[#516256]">
                  ({quickStatelessResult.prediction.scientific_name})
                </span>
              </h3>
            </div>
            <div className="flex items-center gap-2">
              <QualityBadge severity={quickStatelessResult.prediction.quality.severity} />
              <AssessmentBadge assessment={quickStatelessResult.open_set.assessment} size="md" />
            </div>
          </div>
          <p className="mt-2 text-xs text-[#516256]">
            Novelty Score:{' '}
            <strong className="font-mono-code">{quickStatelessResult.open_set.novelty_score.toFixed(4)}</strong> |
            Calibrated Confidence:{' '}
            <strong className="font-mono-code">
              {((quickStatelessResult.prediction.calibrated_confidence || 0) * 100).toFixed(1)}%
            </strong>{' '}
            | {quickStatelessResult.open_set.reasons.join(' ')}
          </p>
        </div>
      )}

      {/* Full Investigation Result */}
      {result && <InvestigationDetailView result={result} />}
    </div>
  );
};
