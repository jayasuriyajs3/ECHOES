import React, { useState } from 'react';
import { Compass, MapPin } from 'lucide-react';

export interface EcologicalSitePreset {
  id: string;
  label: string;
  shortLabel: string;
  region: string;
  lat: number;
  lon: number;
  elevation: string;
  dx: number;
  dy: number;
  anchor: 'start' | 'end' | 'middle';
}

const WESTERN_GHATS_SITES: EcologicalSitePreset[] = [
  { id: 'ooty', label: 'Ooty / Coonoor Ridge', shortLabel: 'Ooty Ridge', region: 'Nilgiris Core', lat: 11.412, lon: 76.695, elevation: '2,240 m', dx: 8, dy: 4, anchor: 'start' },
  { id: 'mudumalai', label: 'Mudumalai Sanctuary', shortLabel: 'Mudumalai', region: 'Nilgiri North Slope', lat: 11.586, lon: 76.554, elevation: '960 m', dx: 8, dy: -6, anchor: 'start' },
  { id: 'silent_valley', label: 'Silent Valley NP', shortLabel: 'Silent Valley', region: 'Palakkad Hills', lat: 11.09, lon: 76.44, elevation: '1,050 m', dx: -8, dy: 8, anchor: 'end' },
  { id: 'wayanad', label: 'Wayanad Plateau', shortLabel: 'Wayanad', region: 'North Kerala Ghats', lat: 11.685, lon: 76.132, elevation: '880 m', dx: -8, dy: -5, anchor: 'end' },
  { id: 'valparai', label: 'Valparai / Anamalai', shortLabel: 'Valparai', region: 'Central Western Ghats', lat: 10.326, lon: 76.955, elevation: '1,190 m', dx: 8, dy: 3, anchor: 'start' },
  { id: 'periyar', label: 'Periyar Reserve', shortLabel: 'Periyar', region: 'South Western Ghats', lat: 9.462, lon: 77.236, elevation: '900 m', dx: 8, dy: 3, anchor: 'start' },
  { id: 'bengaluru', label: 'Bengaluru Canopy Park', shortLabel: 'Bengaluru', region: 'Deccan Edge', lat: 12.971, lon: 77.594, elevation: '920 m', dx: 8, dy: 3, anchor: 'start' },
];

// Geographic viewport spanning Southern India & Western Ghats
const MIN_LAT = 8.0;
const MAX_LAT = 15.5;
const MIN_LON = 73.5;
const MAX_LON = 80.5;
const SVG_W = 460;
const SVG_H = 300;

function project(lat: number, lon: number): { x: number; y: number } {
  const x = ((lon - MIN_LON) / (MAX_LON - MIN_LON)) * SVG_W;
  const y = SVG_H - ((lat - MIN_LAT) / (MAX_LAT - MIN_LAT)) * SVG_H;
  return { x, y };
}

function unproject(x: number, y: number): { lat: number; lon: number } {
  const lon = MIN_LON + (x / SVG_W) * (MAX_LON - MIN_LON);
  const lat = MIN_LAT + ((SVG_H - y) / SVG_H) * (MAX_LAT - MIN_LAT);
  return {
    lat: Number(Math.min(MAX_LAT, Math.max(MIN_LAT, lat)).toFixed(3)),
    lon: Number(Math.min(MAX_LON, Math.max(MIN_LON, lon)).toFixed(3)),
  };
}

// Approximate coastline polygon path of Peninsular India inside [73.5..80.5] x [8.0..15.5]
const PENINSULAR_COAST_PTS: Array<[number, number]> = [
  [15.5, 73.8],
  [14.8, 74.12],
  [13.9, 74.55],
  [12.9, 74.82],
  [11.9, 75.35],
  [11.2, 75.77],
  [9.95, 76.22],
  [8.9, 76.58],
  [8.08, 77.54],
  [9.25, 79.15],
  [10.3, 79.88],
  [11.95, 79.85],
  [13.08, 80.28],
  [14.45, 80.18],
  [15.5, 80.15],
];

// Approximate Western Ghats escarpment ridge
const GHATS_BAND_PTS: Array<[number, number]> = [
  [15.3, 74.35],
  [14.2, 74.85],
  [13.1, 75.38],
  [12.1, 75.82],
  [11.41, 76.68],
  [10.4, 77.05],
  [9.5, 77.25],
  [8.55, 77.32],
];

interface Props {
  latitude: string;
  longitude: string;
  interactive?: boolean;
  onSelectLocation?: (lat: string, lon: string, label?: string) => void;
}

export const EcologicalMap: React.FC<Props> = ({
  latitude,
  longitude,
  interactive = true,
  onSelectLocation,
}) => {
  const [hoveredSite, setHoveredSite] = useState<EcologicalSitePreset | null>(null);
  const [cursorCoords, setCursorCoords] = useState<{ lat: number; lon: number } | null>(null);

  const parsedLat = Number(latitude);
  const parsedLon = Number(longitude);
  const hasValidPin =
    latitude.trim() !== '' &&
    longitude.trim() !== '' &&
    !Number.isNaN(parsedLat) &&
    !Number.isNaN(parsedLon);

  const pinInBounds =
    hasValidPin &&
    parsedLat >= MIN_LAT &&
    parsedLat <= MAX_LAT &&
    parsedLon >= MIN_LON &&
    parsedLon <= MAX_LON;

  const pinPos = pinInBounds ? project(parsedLat, parsedLon) : null;

  const coastPath =
    PENINSULAR_COAST_PTS.map(([la, lo], i) => {
      const p = project(la, lo);
      return `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`;
    }).join(' ') + ' Z';

  const ghatsPath = GHATS_BAND_PTS.map(([la, lo], i) => {
    const p = project(la, lo);
    return `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`;
  }).join(' ');

  const nilgiriCenter = project(11.42, 76.62);

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!interactive || !onSelectLocation) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = SVG_W / rect.width;
    const scaleY = SVG_H / rect.height;
    const coords = unproject((e.clientX - rect.left) * scaleX, (e.clientY - rect.top) * scaleY);
    onSelectLocation(String(coords.lat), String(coords.lon));
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!interactive) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = SVG_W / rect.width;
    const scaleY = SVG_H / rect.height;
    setCursorCoords(unproject((e.clientX - rect.left) * scaleX, (e.clientY - rect.top) * scaleY));
  };

  return (
    <div className="rounded-xl border border-[#DCE2D8] bg-[#FAFBF9] p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-1.5 font-semibold text-[#16241B]">
          <Compass className="h-3.5 w-3.5 text-[#1B5E3F]" />
          <span>Western Ghats &amp; Nilgiris Ecological Map</span>
        </div>
        <span className="font-mono-code text-[11px] text-[#516256]">
          {hoveredSite
            ? `${hoveredSite.label} (${hoveredSite.elevation})`
            : cursorCoords
            ? `Cursor: ${cursorCoords.lat.toFixed(2)}°N, ${cursorCoords.lon.toFixed(2)}°E`
            : interactive
            ? 'Click map or pin to set coordinates'
            : 'Spatial Observation Pin'}
        </span>
      </div>

      <div className="overflow-hidden rounded-lg border border-[#DCE2D8] bg-[#EAF2F6]">
        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className={`h-auto w-full select-none ${interactive ? 'cursor-crosshair' : ''}`}
          role="img"
          aria-label="Interactive Western Ghats and Nilgiris ecological coordinate map"
          onClick={handleSvgClick}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setCursorCoords(null)}
        >
          {/* Lat/Lon Grid */}
          {[9, 10, 11, 12, 13, 14, 15].map((la) => {
            const p = project(la, MIN_LON);
            return (
              <g key={`lat-${la}`}>
                <line x1={0} y1={p.y} x2={SVG_W} y2={p.y} stroke="#D5E3EB" strokeWidth={0.75} strokeDasharray="3 3" />
                <text x={6} y={p.y - 3} fontSize={8} fill="#6B8291" fontFamily="monospace">
                  {la}°N
                </text>
              </g>
            );
          })}
          {[74, 75, 76, 77, 78, 79, 80].map((lo) => {
            const p = project(MIN_LAT, lo);
            return (
              <g key={`lon-${lo}`}>
                <line x1={p.x} y1={0} x2={p.x} y2={SVG_H} stroke="#D5E3EB" strokeWidth={0.75} strokeDasharray="3 3" />
                <text x={p.x + 3} y={SVG_H - 5} fontSize={8} fill="#6B8291" fontFamily="monospace">
                  {lo}°E
                </text>
              </g>
            );
          })}

          {/* Peninsular Landmass */}
          <path d={coastPath} fill="#F4F6EF" stroke="#B7C8BA" strokeWidth={1.2} />

          {/* Western Ghats Forest Escarpment Band */}
          <path
            d={ghatsPath}
            fill="none"
            stroke="#CBE2D3"
            strokeWidth={22}
            strokeLinecap="round"
            strokeLinejoin="round"
            opacity={0.75}
          />
          <path
            d={ghatsPath}
            fill="none"
            stroke="#1B5E3F"
            strokeWidth={1.3}
            strokeDasharray="4 4"
            opacity={0.5}
          />

          {/* Nilgiris Biosphere Reserve Halo */}
          <circle
            cx={nilgiriCenter.x}
            cy={nilgiriCenter.y}
            r={28}
            fill="#1B5E3F"
            fillOpacity={0.1}
            stroke="#1B5E3F"
            strokeWidth={1}
            strokeDasharray="3 2"
          />
          <text
            x={nilgiriCenter.x + 28}
            y={nilgiriCenter.y - 24}
            fontSize={8}
            fontWeight="600"
            fill="#1B5E3F"
          >
            NILGIRIS BIOSPHERE
          </text>

          {/* Reference Field Sites */}
          {WESTERN_GHATS_SITES.map((site) => {
            const pos = project(site.lat, site.lon);
            return (
              <g
                key={site.id}
                onMouseEnter={() => setHoveredSite(site)}
                onMouseLeave={() => setHoveredSite(null)}
                onClick={(e) => {
                  e.stopPropagation();
                  if (interactive && onSelectLocation) {
                    onSelectLocation(String(site.lat), String(site.lon), site.label);
                  }
                }}
                className={interactive ? 'cursor-pointer' : ''}
              >
                <circle cx={pos.x} cy={pos.y} r={4} fill="#FFFFFF" stroke="#1B5E3F" strokeWidth={1.5} />
                <text
                  x={pos.x + site.dx}
                  y={pos.y + site.dy}
                  textAnchor={site.anchor}
                  fontSize={8}
                  fontWeight="500"
                  fill="#24352B"
                >
                  {site.shortLabel}
                </text>
              </g>
            );
          })}

          {/* Active Observation Coordinate Pin */}
          {pinPos && (
            <g>
              <circle cx={pinPos.x} cy={pinPos.y} r={11} fill="#9D174D" fillOpacity={0.18} />
              <circle cx={pinPos.x} cy={pinPos.y} r={5.5} fill="#9D174D" stroke="#FFFFFF" strokeWidth={2} />
            </g>
          )}
        </svg>
      </div>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#516256]">
        <div className="flex items-center gap-1.5">
          <MapPin className="h-3.5 w-3.5 text-[#9D174D]" />
          {hasValidPin ? (
            <span className="font-mono-code font-medium text-[#16241B]">
              Active Pin: {parsedLat.toFixed(3)}°N, {parsedLon.toFixed(3)}°E
              {!pinInBounds && ' (Outside regional map frame — still sent to GBIF check)'}
            </span>
          ) : (
            <span>No coordinates active (missing location returns ecological uncertainty)</span>
          )}
        </div>
        <span className="text-[10px] text-[#6B7B70]">Western Ghats Reference Transects</span>
      </div>
    </div>
  );
};
