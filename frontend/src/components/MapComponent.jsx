import React, { useEffect, useMemo, useState } from 'react';
import { MapContainer, TileLayer, GeoJSON, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000';

const probabilityColor = (probability) => {
  if (probability > 0.8) return '#8b1e3f';
  if (probability > 0.6) return '#d1495b';
  if (probability > 0.4) return '#edae49';
  if (probability > 0.2) return '#f9dc5c';
  return '#87c38f';
};

const uncertaintyColor = (uncertainty) => {
  if (uncertainty > 0.3) return '#d97706';
  if (uncertainty > 0.2) return '#f59e0b';
  if (uncertainty > 0.1) return '#60a5fa';
  return '#1d4ed8';
};

function Legend({ viewMode }) {
  const items =
    viewMode === 'probability'
      ? [
          { label: 'Low risk', color: '#87c38f' },
          { label: 'Moderate', color: '#f9dc5c' },
          { label: 'Elevated', color: '#edae49' },
          { label: 'High risk', color: '#d1495b' },
          { label: 'Severe', color: '#8b1e3f' },
        ]
      : [
          { label: 'Stable', color: '#1d4ed8' },
          { label: 'Watch', color: '#60a5fa' },
          { label: 'Uncertain', color: '#f59e0b' },
          { label: 'Very uncertain', color: '#d97706' },
        ];

  return (
    <div className="absolute bottom-4 left-4 z-[1000] w-52 rounded-xl bg-white/95 p-4 shadow-xl backdrop-blur">
      <p className="mb-3 text-xs font-semibold uppercase tracking-[0.22em] text-slate-500">
        {viewMode === 'probability' ? 'Flood Probability' : 'Model Uncertainty'}
      </p>
      <div className="space-y-2">
        {items.map((item) => (
          <div key={item.label} className="flex items-center justify-between gap-3 text-sm text-slate-700">
            <div className="flex items-center gap-2">
              <span
                className="h-3 w-3 rounded-full border border-white/70"
                style={{ backgroundColor: item.color }}
              />
              <span>{item.label}</span>
            </div>
          </div>
        ))}
      </div>
      {viewMode === 'uncertainty' ? (
        <p className="mt-3 text-xs text-amber-700">
          Amber outlines mark hexes with flood risk above 50% and uncertainty above 20%.
        </p>
      ) : null}
    </div>
  );
}

function MapUpdater({ geoData }) {
  const map = useMap();

  useEffect(() => {
    if (!geoData?.features?.length) {
      return;
    }
    const coordinates = geoData.features[0]?.geometry?.coordinates?.[0]?.[0];
    if (!coordinates) {
      return;
    }
    map.setView([coordinates[1], coordinates[0]], 11);
  }, [geoData, map]);

  return null;
}

const MapComponent = ({ city }) => {
  const [geoData, setGeoData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [viewMode, setViewMode] = useState('probability');

  useEffect(() => {
    const fetchData = async () => {
      setLoading(true);
      try {
        const response = await axios.get(`${API_BASE}/api/predict/${city}`);
        setGeoData(response.data);
      } catch (error) {
        console.error('Error fetching map data:', error);
      } finally {
        setLoading(false);
      }
    };

    if (city) {
      fetchData();
    }
  }, [city]);

  const style = useMemo(
    () => (feature) => {
      const probability = feature?.properties?.calibrated_prob ?? feature?.properties?.flood_prob ?? 0;
      const uncertainty = feature?.properties?.uncertainty ?? 0;
      const isHighRiskUnsure = probability > 0.5 && uncertainty > 0.2;

      return {
        fillColor: viewMode === 'probability' ? probabilityColor(probability) : uncertaintyColor(uncertainty),
        weight: isHighRiskUnsure ? 2.4 : 1,
        opacity: 1,
        color: isHighRiskUnsure ? '#b45309' : '#ffffff',
        dashArray: isHighRiskUnsure ? '5 5' : '3',
        fillOpacity: 0.76,
      };
    },
    [viewMode]
  );

  const onEachFeature = (feature, layer) => {
    if (!feature?.properties) {
      return;
    }
    const probability = feature.properties.calibrated_prob ?? feature.properties.flood_prob ?? 0;
    const uncertainty = feature.properties.uncertainty ?? 0;
    layer.bindTooltip(
      `Flood Risk: ${(probability * 100).toFixed(0)}% | Confidence: ±${(uncertainty * 100).toFixed(0)}%`,
      { sticky: true }
    );
    layer.bindPopup(
      `Hex ID: ${feature.properties.hex_id}<br/>Flood Risk: ${(probability * 100).toFixed(2)}%<br/>Confidence: ±${(uncertainty * 100).toFixed(2)}%`
    );
  };

  return (
    <div className="relative w-full h-[600px] overflow-hidden rounded-2xl border border-slate-200 shadow-lg">
      <div className="absolute right-4 top-4 z-[1000] flex items-center gap-2 rounded-full bg-white/95 p-2 shadow-lg backdrop-blur">
        <button
          type="button"
          className={`rounded-full px-4 py-2 text-sm font-medium transition ${viewMode === 'probability' ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-700'}`}
          onClick={() => setViewMode('probability')}
        >
          Risk
        </button>
        <button
          type="button"
          className={`rounded-full px-4 py-2 text-sm font-medium transition ${viewMode === 'uncertainty' ? 'bg-amber-500 text-slate-950' : 'bg-slate-100 text-slate-700'}`}
          onClick={() => setViewMode('uncertainty')}
        >
          Confidence
        </button>
      </div>

      <Legend viewMode={viewMode} />

      {loading ? (
        <div className="absolute inset-0 z-[1000] flex items-center justify-center bg-white/75 text-lg font-semibold text-slate-700">
          Loading prediction map...
        </div>
      ) : null}

      <MapContainer center={[12.9716, 77.5946]} zoom={11} style={{ height: '100%', width: '100%' }}>
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        {geoData ? (
          <>
            <MapUpdater geoData={geoData} />
            <GeoJSON data={geoData} style={style} onEachFeature={onEachFeature} />
          </>
        ) : null}
      </MapContainer>
    </div>
  );
};

export default MapComponent;
