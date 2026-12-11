import { useEffect, useMemo, useRef, useState } from 'react';
import { DeckGL } from '@deck.gl/react';
import { FlyToInterpolator, MapView, _GlobeView as GlobeView } from '@deck.gl/core';
import { HeatmapLayer } from '@deck.gl/aggregation-layers';
import { ScatterplotLayer } from '@deck.gl/layers';
import { H3HexagonLayer } from '@deck.gl/geo-layers';
import Map from 'react-map-gl/maplibre';
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { RadialBarChart, RadialBar, PolarAngleAxis, ResponsiveContainer } from 'recharts';
import { AnimatePresence, motion } from 'framer-motion';
import { cellToLatLng } from 'h3-js';
import platformConfig from './config/platformConfig';
import LandingPage from './LandingPage.jsx';
import './App.css';

gsap.registerPlugin(ScrollTrigger);
gsap.ticker.lagSmoothing(0);

const API_BASE = platformConfig.apiBase;
const MAP_STYLE = 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json';

const STATUS_STEPS = platformConfig.coldStart.statusSteps;
const TIMELINE_ITEMS = platformConfig.frontend.timelineItems;
const HERO_TO_MAP_DURATION_MS = 2200;
const HERO_TO_MAP_EASING = (t) => t * (2 - t);

const CITY_VIEW_STATES = {
  bengaluru: { longitude: 77.5946, latitude: 12.9716, zoom: 11, pitch: 45, bearing: -12 },
  mumbai: { longitude: 72.8777, latitude: 19.076, zoom: 11, pitch: 45, bearing: -14 },
  chennai: { longitude: 80.2707, latitude: 13.0827, zoom: 11, pitch: 45, bearing: -10 },
  delhi: { longitude: 77.1025, latitude: 28.7041, zoom: 11, pitch: 45, bearing: -8 },
  hyderabad: { longitude: 78.4867, latitude: 17.385, zoom: 11, pitch: 45, bearing: -12 },
};

function cityLabel(city) {
  if (!city) return 'City';
  return city.charAt(0).toUpperCase() + city.slice(1);
}

const IST_FORMAT = new Intl.DateTimeFormat('en-IN', {
  timeZone: 'Asia/Kolkata',
  day: 'numeric',
  month: 'short',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
});

function formatIst(isoUtc) {
  return isoUtc ? `${IST_FORMAT.format(new Date(isoUtc))} IST` : '—';
}

function formatUtc(isoUtc) {
  return isoUtc ? `${isoUtc.slice(5, 10)} ${isoUtc.slice(11, 16)} UTC` : '';
}

// Recorded scenarios (real model outputs exported from the training server).
function useScenarios() {
  const [scenarios, setScenarios] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_BASE}/api/scenarios`)
      .then((response) => {
        if (!response.ok) throw new Error(`Backend returned ${response.status}`);
        return response.json();
      })
      .then((body) => {
        if (cancelled) return;
        setScenarios(body.scenarios ?? []);
        if (!body.scenarios?.length) setError('No recorded scenarios on the backend.');
      })
      .catch(() => {
        if (!cancelled) setError('Backend unreachable: start the demo API on port 8000.');
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return { scenarios, error };
}

function splitHeadline(text) {
  return text.split('').map((char, index) => (
    <span className="headline-char" key={`${char}-${index}`}>
      {char === ' ' ? '\u00A0' : char}
    </span>
  ));
}

function computeAverageRisk(rows) {
  if (!rows.length) {
    return 0;
  }
  return rows.reduce((sum, row) => sum + row.p, 0) / rows.length;
}

const CHANGE_THRESHOLD = 0.1;

function deriveHourStats(rows) {
  let predicted = 0;
  let observed = 0;
  let rising = 0;
  let falling = 0;
  for (const row of rows) {
    if (row.p >= 0.5) predicted += 1;
    if (row.obs) observed += 1;
    if ((row.dp ?? 0) >= CHANGE_THRESHOLD) rising += 1;
    if ((row.dp ?? 0) <= -CHANGE_THRESHOLD) falling += 1;
  }
  return { predicted, observed, rising, falling };
}

function changeColor(dp) {
  const strength = Math.min(Math.abs(dp) / 0.25, 1);
  const alpha = Math.round(60 + strength * 190);
  return dp >= 0 ? [255, 59, 48, alpha] : [0, 122, 255, alpha];
}

function buildPredictionPoints(rows) {
  return rows.map((row) => {
    const [lat, lng] = cellToLatLng(row.h3);
    return {
      position: [lng, lat],
      risk: row.p,
      uncertainty: row.u,
      depth: row.d,
    };
  });
}

function buildAmbientPoints() {
  return Array.from({ length: 200 }, (_, index) => {
    const angle = (index / 200) * Math.PI * 2;
    const ring = index % 12;
    return {
      position: [
        platformConfig.map.heroLongitude + Math.cos(angle) * (0.25 + ring * 0.012),
        platformConfig.map.heroLatitude + Math.sin(angle) * (0.2 + ring * 0.01),
      ],
      radius: 600 + ring * 48,
    };
  });
}

function useIsMobile() {
  const [isMobile, setIsMobile] = useState(() => {
    if (typeof window === 'undefined') {
      return false;
    }
    return window.innerWidth <= 900;
  });

  useEffect(() => {
    const onResize = () => setIsMobile(window.innerWidth <= 900);
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  return isMobile;
}

function usePredictionController(targetTimestamp, selectedCity, scenarioId) {
  const [rows, setRows] = useState([]);
  const [status, setStatus] = useState('idle');
  const [countdown, setCountdown] = useState(platformConfig.coldStart.defaultEstimatedTimeSeconds);
  const pollRef = useRef(null);
  const countdownRef = useRef(null);

  const stopPolling = () => {
    if (pollRef.current) {
      clearTimeout(pollRef.current);
      pollRef.current = null;
    }
    if (countdownRef.current) {
      clearInterval(countdownRef.current);
      countdownRef.current = null;
    }
  };

  const fetchPrediction = async () => {
    if (!targetTimestamp) {
      return;
    }
    const payload = {
      city: selectedCity,
      target_timestamp: targetTimestamp,
      scenario_id: scenarioId,
    };

    setStatus((current) => (current === 'ready' ? 'refreshing' : 'loading'));
    try {
      const response = await fetch(`${API_BASE}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (response.status === 202) {
        const body = await response.json();
        setStatus('waking');
        setCountdown(Math.max(Math.ceil(body.estimated_time ?? platformConfig.coldStart.defaultEstimatedTimeSeconds), 5));
        stopPolling();
        countdownRef.current = setInterval(() => {
          setCountdown((value) => Math.max(value - 1, 0));
        }, 1000);
        pollRef.current = setTimeout(fetchPrediction, body.retry_in ?? platformConfig.coldStart.retryInMs);
        return;
      }

      if (!response.ok) {
        throw new Error(`Prediction failed with ${response.status}`);
      }

      const data = await response.json();
      setRows(data);
      setStatus('ready');
      stopPolling();
    } catch (error) {
      console.error(error);
      setStatus('error');
      stopPolling();
    }
  };

  useEffect(() => {
    stopPolling();
    fetchPrediction();
    return stopPolling;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetTimestamp, selectedCity, scenarioId]);

  return { rows, status, countdown };
}

function HeroSection({ onExplore, transitioning, selectedCity }) {
  const heroRef = useRef(null);

  useEffect(() => {
    const ctx = gsap.context(() => {
      gsap.from('.headline-char', {
        opacity: 0,
        y: 24,
        stagger: 0.03,
        duration: 0.55,
        ease: 'power3.out',
      });
      gsap.from('.hero-subline, .hero-cta', {
        opacity: 0,
        y: 16,
        duration: 0.5,
        ease: 'power3.out',
        stagger: 0.12,
        delay: 0.35,
      });
    }, heroRef);
    return () => ctx.revert();
  }, []);

  return (
    <section className={`hero-shell ${transitioning ? 'hero-shell-transitioning' : ''}`} ref={heroRef}>
      <div className={`hero-card ${transitioning ? 'hero-card-transitioning' : ''}`}>
        <p className="eyebrow">{platformConfig.frontend.heroEyebrow}</p>
        <h1 className="hero-title">{splitHeadline('Urban Flood Intelligence')}</h1>
        <p className="hero-subline">{cityLabel(selectedCity)} · Real-time ST-GNN · H3 Resolution 9</p>
        <button className="hero-cta" type="button" onClick={onExplore} disabled={transitioning}>
          Explore Live Forecast →
          <span className="cta-shimmer" />
        </button>
      </div>
    </section>
  );
}

function ScrollStory({ muted }) {
  const sectionRef = useRef(null);

  useEffect(() => {
    const ctx = gsap.context(() => {
      ScrollTrigger.create({
        trigger: sectionRef.current,
        start: 'top top',
        end: '+=1400',
        scrub: true,
        pin: true,
      });

      gsap.from('.timeline-card', {
        opacity: 0,
        x: 40,
        duration: 0.5,
        stagger: 0.16,
        ease: 'power3.out',
        scrollTrigger: {
          trigger: sectionRef.current,
          start: 'top top+=80',
        },
      });

      gsap.fromTo(
        '.timeline-progress',
        { scaleY: 0 },
        {
          scaleY: 1,
          transformOrigin: 'top center',
          ease: 'none',
          scrollTrigger: {
            trigger: sectionRef.current,
            start: 'top top',
            end: 'bottom bottom',
            scrub: true,
          },
        }
      );
    }, sectionRef);

    return () => ctx.revert();
  }, []);

  return (
    <section className={`story-shell ${muted ? 'story-muted' : ''}`} ref={sectionRef}>
      <div className="story-grid">
        <div className="timeline-rail">
          <div className="timeline-progress" />
        </div>
        <div className="timeline-content">
          {TIMELINE_ITEMS.map((item) => (
            <article className="timeline-card" key={item.title}>
              <div className="timeline-icon">{item.icon}</div>
              <div>
                <h3>{item.title}</h3>
                <p>{item.copy}</p>
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}

function ColdStartOverlay({ status, countdown }) {
  const elapsed = Math.max(platformConfig.coldStart.defaultEstimatedTimeSeconds - countdown, 0);
  const activeIndex = status === 'waking'
    ? Math.min(STATUS_STEPS.length - 1, Math.floor(elapsed / 7))
    : -1;

  return (
    <AnimatePresence>
      {status === 'waking' ? (
        <motion.div
          className="cold-overlay"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0, scale: 1.02 }}
          transition={{ duration: 0.6, ease: 'easeOut' }}
        >
          <div className="cold-network" aria-hidden="true">
            <span />
            <span />
            <span />
            <span />
          </div>
          <h2>Initializing UrbanFlow AI Engine</h2>
          <p>Estimated warm-up: {countdown}s</p>
          <div className="status-pill-row">
            {STATUS_STEPS.map((step, index) => (
              <div className={`status-pill ${index <= activeIndex ? 'active' : ''}`} key={step}>
                {step}
              </div>
            ))}
          </div>
        </motion.div>
      ) : null}
    </AnimatePresence>
  );
}

function DrawerContent({
  avgRisk, targetTimestamp, status, showConfidence, setShowConfidence, selectedCity,
  viewMode, setViewMode, showObserved, setShowObserved, scenario,
}) {
  const modelName = scenario?.model_id?.split('/')[0] ?? 'model';
  return (
    <div className="drawer-card">
      <p className="eyebrow">Mean Flood Probability</p>
      <div className="donut-wrap">
        <ResponsiveContainer width="100%" height={180}>
          <RadialBarChart
            innerRadius="68%"
            outerRadius="100%"
            data={[{ name: 'risk', value: Math.round(avgRisk * 100), fill: '#FF3B30' }]}
            startAngle={90}
            endAngle={-270}
          >
            <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
            <RadialBar dataKey="value" cornerRadius={24} />
          </RadialBarChart>
        </ResponsiveContainer>
        <div className="donut-value">{Math.round(avgRisk * 100)}%</div>
      </div>
      <div className="view-mode-row" role="radiogroup" aria-label="Map view">
        <button type="button" className={viewMode === 'risk' ? 'active' : ''} onClick={() => setViewMode('risk')}>
          Flood risk
        </button>
        <button type="button" className={viewMode === 'change' ? 'active' : ''} onClick={() => setViewMode('change')}>
          Change vs dry hour
        </button>
      </div>
      {viewMode === 'risk' ? (
        <div className="legend-list">
          <div><span className="risk-dot low" />Low Risk</div>
          <div><span className="risk-dot med" />Moderate</div>
          <div><span className="risk-dot high" />High Risk</div>
        </div>
      ) : (
        <div className="legend-list">
          <div><span className="risk-dot high" />Risk rising</div>
          <div><span className="risk-dot change-down" />Risk falling</div>
          <div className="legend-note">vs {formatIst(scenario?.baseline_utc)}</div>
        </div>
      )}
      <label className="toggle-row">
        <span>Show observed floods</span>
        <input type="checkbox" checked={showObserved} onChange={() => setShowObserved((value) => !value)} />
      </label>
      <label className="toggle-row">
        <span>Show model uncertainty</span>
        <input type="checkbox" checked={showConfidence} onChange={() => setShowConfidence((value) => !value)} />
      </label>
      <div className="metadata-chip">
        {cityLabel(selectedCity)} · Recorded model replay · GATv2 + GRU (physics fine-tuned) · {formatIst(targetTimestamp)}
      </div>
      <div className="metadata-chip metadata-chip-muted" title={scenario?.checkpoint_sha256 ?? ''}>
        {modelName} · {status === 'error' ? 'hour unavailable' : `${scenario?.num_hexes ?? 0} H3 cells`}
      </div>
    </div>
  );
}

function Dashboard({
  rows, hourIndex, setHourIndex, scenario, scenarioError, status, mapVisible, viewState, setViewState,
  selectedCity, setSelectedCity, cities,
}) {
  const isMobile = useIsMobile();
  const hours = scenario?.hours ?? [];
  const targetTimestamp = hours[hourIndex]?.timestamp_utc ?? null;
  const predictionPoints = useMemo(() => buildPredictionPoints(rows), [rows]);
  const stats = useMemo(() => deriveHourStats(rows), [rows]);
  const avgRisk = useMemo(() => computeAverageRisk(rows), [rows]);
  const changedRows = useMemo(() => rows.filter((row) => Math.abs(row.dp ?? 0) >= 0.03), [rows]);
  const observedRows = useMemo(() => rows.filter((row) => row.obs), [rows]);
  const [viewMode, setViewMode] = useState('risk');
  const [showObserved, setShowObserved] = useState(false);
  const [showConfidence, setShowConfidence] = useState(false);
  const [sheetExpanded, setSheetExpanded] = useState(false);
  const [riskRadius, setRiskRadius] = useState(0);
  const [riskIntensity, setRiskIntensity] = useState(0.8);

  useEffect(() => {
    if (!predictionPoints.length || status !== 'ready') {
      return undefined;
    }

    const introState = { radius: 0 };
    const pulseState = { intensity: 0.8 };
    setRiskRadius(0);

    const introTween = gsap.to(introState, {
      radius: 35,
      duration: 1.2,
      ease: 'power3.out',
      onUpdate: () => setRiskRadius(introState.radius),
    });

    const pulseTween = gsap.to(pulseState, {
      intensity: 1.0,
      duration: 2,
      repeat: -1,
      yoyo: true,
      ease: 'power2.inOut',
      onUpdate: () => setRiskIntensity(pulseState.intensity),
    });

    return () => {
      introTween.kill();
      pulseTween.kill();
    };
  }, [predictionPoints, status]);

  const layers = useMemo(() => {
    const baseLayers = viewMode === 'change' ? [
      new H3HexagonLayer({
        id: 'change-hexes',
        data: changedRows,
        getHexagon: (d) => d.h3,
        getFillColor: (d) => changeColor(d.dp),
        stroked: false,
        extruded: false,
        pickable: false,
        updateTriggers: { getFillColor: [changedRows] },
      }),
    ] : [
      new HeatmapLayer({
        id: 'risk-heatmap',
        data: predictionPoints,
        getPosition: (d) => d.position,
        getWeight: (d) => d.risk,
        radiusPixels: riskRadius,
        intensity: riskIntensity,
        threshold: 0.03,
        colorRange: [
          [0, 148, 255, 0],
          [255, 159, 10, 180],
          [255, 59, 48, 230],
        ],
        aggregation: 'SUM',
      }),
    ];

    if (showConfidence) {
      baseLayers.push(
        new HeatmapLayer({
          id: 'uncertainty-heatmap',
          data: predictionPoints,
          getPosition: (d) => d.position,
          getWeight: (d) => d.uncertainty,
          radiusPixels: 28,
          intensity: 0.7,
          threshold: 0.02,
          opacity: 0.4,
          colorRange: [
            [94, 96, 206, 0],
            [120, 91, 210, 120],
            [83, 156, 217, 180],
            [46, 196, 182, 235],
          ],
          aggregation: 'SUM',
        })
      );
    }

    if (showObserved) {
      baseLayers.push(
        new H3HexagonLayer({
          id: 'observed-hexes',
          data: observedRows,
          getHexagon: (d) => d.h3,
          filled: false,
          stroked: true,
          getLineColor: [20, 20, 20, 220],
          lineWidthUnits: 'pixels',
          getLineWidth: 1.5,
          extruded: false,
        })
      );
    }

    return baseLayers;
  }, [predictionPoints, riskRadius, riskIntensity, showConfidence, viewMode, changedRows, showObserved, observedRows]);

  const isLoadingPanels = status === 'loading' || status === 'refreshing';

  return (
    <section className="dashboard-shell" id="dashboard">
      <div className={`dashboard-map ${mapVisible ? 'map-visible' : ''}`}>
        <div className={`map-layer ${mapVisible ? 'map-layer-visible' : ''}`}>
          <DeckGL
            views={new MapView({ repeat: true })}
            controller
            useDevicePixels={1.5}
            viewState={viewState}
            onViewStateChange={({ viewState: next }) => setViewState(next)}
            layers={layers}
          >
            <Map
              mapStyle={MAP_STYLE}
              reuseMaps
            />
          </DeckGL>
        </div>

        <div className="city-switcher glass-pill">
          <label htmlFor="city-switcher-select">City</label>
          <select
            id="city-switcher-select"
            value={selectedCity}
            onChange={(event) => setSelectedCity(event.target.value)}
          >
            {cities.map((city) => (
              <option value={city} key={city}>{cityLabel(city)}</option>
            ))}
          </select>
        </div>

        <div className="weather-pill">
          {scenarioError ? (
            <span>⚠️ {scenarioError}</span>
          ) : status === 'error' ? (
            <span>⚠️ No prediction for this hour</span>
          ) : (
            <>
              <span title="Hexes the model puts at ≥ 50% flood probability">Predicted ≥50%: {stats.predicted}</span>
              <span title="Hexes labelled flooded by the hazard engine for this hour">Observed: {stats.observed}</span>
              <span title={`Hexes whose probability changed by ≥ ${CHANGE_THRESHOLD} vs the dry hour`}>
                ▲ {stats.rising} · ▼ {stats.falling}
              </span>
            </>
          )}
        </div>

        {!isMobile ? (
          <motion.aside
            className="analytics-drawer"
            initial={{ x: '-100%', opacity: 0 }}
            animate={{ x: mapVisible ? 0 : '-100%', opacity: mapVisible ? 1 : 0 }}
            transition={{ duration: 0.5, delay: 0.3, ease: [0.22, 1, 0.36, 1] }}
          >
            {isLoadingPanels ? (
              <div className="drawer-card skeleton-card">
                <div className="skeleton-line lg" />
                <div className="skeleton-circle" />
                <div className="skeleton-line" />
                <div className="skeleton-line" />
                <div className="skeleton-line" />
              </div>
            ) : (
              <DrawerContent
                avgRisk={avgRisk}
                targetTimestamp={targetTimestamp}
                status={status}
                showConfidence={showConfidence}
                setShowConfidence={setShowConfidence}
                selectedCity={selectedCity}
                viewMode={viewMode}
                setViewMode={setViewMode}
                showObserved={showObserved}
                setShowObserved={setShowObserved}
                scenario={scenario}
              />
            )}
          </motion.aside>
        ) : (
          <motion.aside
            className="analytics-sheet"
            initial={{ y: 280, opacity: 0 }}
            animate={{ y: mapVisible ? (sheetExpanded ? 20 : 220) : 280, opacity: mapVisible ? 1 : 0 }}
            transition={{ duration: 0.5, delay: 0.3, ease: [0.22, 1, 0.36, 1] }}
            drag="y"
            dragConstraints={{ top: 0, bottom: 260 }}
            dragElastic={0.1}
            onDragEnd={(_, info) => {
              if (info.offset.y < -40) {
                setSheetExpanded(true);
              }
              if (info.offset.y > 40) {
                setSheetExpanded(false);
              }
            }}
          >
            <div className="sheet-handle" />
            {isLoadingPanels ? (
              <div className="drawer-card skeleton-card">
                <div className="skeleton-line lg" />
                <div className="skeleton-circle" />
                <div className="skeleton-line" />
                <div className="skeleton-line" />
                <div className="skeleton-line" />
              </div>
            ) : (
              <DrawerContent
                avgRisk={avgRisk}
                targetTimestamp={targetTimestamp}
                status={status}
                showConfidence={showConfidence}
                setShowConfidence={setShowConfidence}
                selectedCity={selectedCity}
                viewMode={viewMode}
                setViewMode={setViewMode}
                showObserved={showObserved}
                setShowObserved={setShowObserved}
                scenario={scenario}
              />
            )}
          </motion.aside>
        )}

        <motion.div
          className="time-slider-shell"
          initial={{ y: '100%', opacity: 0 }}
          animate={{ y: mapVisible ? 0 : '100%', opacity: mapVisible ? 1 : 0 }}
          transition={{ duration: 0.5, delay: 0.6, ease: [0.22, 1, 0.36, 1] }}
        >
          <div className="slider-header">
            <span>Storm replay · {hours.length ? `${hourIndex + 1}/${hours.length}` : 'loading'}</span>
            <span>
              {formatIst(targetTimestamp)}
              <small className="slider-utc"> · {formatUtc(targetTimestamp)}</small>
              {hours[hourIndex]?.is_peak ? <strong className="peak-badge">PEAK</strong> : null}
            </span>
          </div>
          <input
            className="timeline-slider"
            type="range"
            min="0"
            max={Math.max(hours.length - 1, 0)}
            step="1"
            value={hourIndex}
            disabled={!hours.length}
            onChange={(event) => setHourIndex(Number(event.target.value))}
          />
          <div className="slider-labels">
            {hours
              .map((hour, index) => ({ hour, index }))
              .filter(({ index }) => index % 6 === 0 || index === hours.length - 1)
              .map(({ hour, index }) => (
                <span key={hour.timestamp_utc} className={index === hourIndex ? 'active' : ''}>
                  {formatIst(hour.timestamp_utc).replace(' IST', '')}
                </span>
              ))}
          </div>
        </motion.div>
      </div>
    </section>
  );
}

function App() {
  const [selectedCity, setSelectedCity] = useState(platformConfig.defaultCity);
  const [hourPick, setHourPick] = useState({ scenarioId: null, index: 0 });
  const [scene, setScene] = useState('hero');
  const [heroViewMode, setHeroViewMode] = useState('globe');
  const [mapVisible, setMapVisible] = useState(false);

  const [heroViewState, setHeroViewState] = useState({
    longitude: platformConfig.map.heroLongitude,
    latitude: platformConfig.map.heroLatitude,
    zoom: platformConfig.map.heroZoom,
    pitch: platformConfig.map.heroPitch,
    bearing: platformConfig.map.heroBearing,
  });

  const [dashboardViewState, setDashboardViewState] = useState({
    longitude: platformConfig.map.heroLongitude,
    latitude: platformConfig.map.heroLatitude,
    zoom: platformConfig.map.heroZoom,
    pitch: platformConfig.map.heroPitch,
    bearing: platformConfig.map.heroBearing,
  });

  const { scenarios, error: scenariosError } = useScenarios();
  const cities = useMemo(() => {
    const available = [...new Set(scenarios.map((s) => s.city))];
    return available.length ? available : [selectedCity];
  }, [scenarios, selectedCity]);
  const scenario = useMemo(() => scenarios.find((s) => s.city === selectedCity) ?? null, [scenarios, selectedCity]);
  const scenarioError = scenariosError || (scenarios.length && !scenario ? `No recorded scenario for ${cityLabel(selectedCity)}.` : null);

  // Each scenario starts on its calm baseline hour, so the replay builds up to the storm.
  const baselineIndex = scenario ? Math.max(scenario.hours.findIndex((h) => h.timestamp_utc === scenario.baseline_utc), 0) : 0;
  const hourIndex = scenario && hourPick.scenarioId === scenario.id ? hourPick.index : baselineIndex;
  const setHourIndex = (index) => setHourPick({ scenarioId: scenario?.id ?? null, index });

  const targetTimestamp = scenario?.hours[hourIndex]?.timestamp_utc ?? null;
  const { rows, status, countdown } = usePredictionController(targetTimestamp, selectedCity, scenario?.id);
  const ambientPoints = useMemo(() => buildAmbientPoints(), []);
  const globeLayers = useMemo(
    () => [
      new ScatterplotLayer({
        id: 'ambient-points',
        data: ambientPoints,
        getPosition: (d) => d.position,
        getRadius: (d) => d.radius,
        radiusUnits: 'meters',
        getFillColor: [255, 255, 255, 68],
        opacity: 0.58,
      }),
    ],
    [ambientPoints]
  );

  useEffect(() => {
    if (scene !== 'hero' || heroViewMode !== 'globe') {
      return undefined;
    }

    let rafId = null;
    let last = performance.now();
    const tick = (now) => {
      const deltaSec = (now - last) / 1000;
      last = now;
      setHeroViewState((current) => ({
        ...current,
        bearing: current.bearing + deltaSec * 0.3,
      }));
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
      }
    };
  }, [scene, heroViewMode]);

  const handleExplore = () => {
    if (scene !== 'hero') {
      return;
    }

    ScrollTrigger.getAll().forEach((trigger) => trigger.kill());
    setScene('transition');
    setHeroViewMode('map');

    const nextViewState = {
      longitude: 77.5946,
      latitude: 12.9716,
      zoom: 11,
      pitch: 45,
      bearing: -12,
      transitionDuration: HERO_TO_MAP_DURATION_MS,
      transitionInterpolator: new FlyToInterpolator(),
      transitionEasing: HERO_TO_MAP_EASING,
    };

    setHeroViewState((current) => ({ ...current, ...nextViewState }));
    setDashboardViewState((current) => ({ ...current, ...nextViewState }));

    window.setTimeout(() => {
      setMapVisible(true);
      document.getElementById('dashboard')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 180);

    window.setTimeout(() => {
      setScene('dashboard');
    }, HERO_TO_MAP_DURATION_MS + 200);
  };

  useEffect(() => {
    if (!mapVisible) {
      return;
    }
    const center = CITY_VIEW_STATES[selectedCity] || CITY_VIEW_STATES[platformConfig.defaultCity];
    const next = {
      ...center,
      transitionDuration: 1000,
      transitionInterpolator: new FlyToInterpolator(),
      transitionEasing: HERO_TO_MAP_EASING,
    };
    setDashboardViewState((current) => ({ ...current, ...next }));
    setHeroViewState((current) => ({ ...current, ...next }));
  }, [selectedCity, mapVisible]);

  return (
    <div className={`app-shell scene-${scene}`}>
      <DeckGL
        className={`hero-globe ${mapVisible ? 'hero-globe-faded' : ''}`}
        layers={globeLayers}
        views={heroViewMode === 'globe' ? new GlobeView() : new MapView({ repeat: true })}
        controller={false}
        viewState={heroViewState}
      />
      {(scene === 'hero' || scene === 'transition') && (
        <LandingPage onExplore={handleExplore} transitioning={scene !== 'hero'} />
      )}
      <Dashboard
        rows={rows}
        hourIndex={hourIndex}
        setHourIndex={setHourIndex}
        scenario={scenario}
        scenarioError={scenarioError}
        cities={cities}
        status={status}
        mapVisible={mapVisible}
        viewState={dashboardViewState}
        setViewState={setDashboardViewState}
        selectedCity={selectedCity}
        setSelectedCity={setSelectedCity}
      />
      <ColdStartOverlay status={status} countdown={countdown} />
    </div>
  );
}

export default App;
