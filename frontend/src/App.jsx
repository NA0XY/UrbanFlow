import { useEffect, useMemo, useRef, useState } from 'react';
import { DeckGL } from '@deck.gl/react';
import { MapView } from '@deck.gl/core';
import { ScatterplotLayer } from '@deck.gl/layers';
import Map from 'react-map-gl/mapbox';
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { RadialBarChart, RadialBar, PolarAngleAxis, ResponsiveContainer } from 'recharts';
import { motion, AnimatePresence } from 'framer-motion';
import { cellToLatLng } from 'h3-js';
import platformConfig from './config/platformConfig';
import './App.css';

gsap.registerPlugin(ScrollTrigger);

const API_BASE = platformConfig.apiBase;
const MAPBOX_TOKEN = platformConfig.mapboxToken;

const CITY = platformConfig.defaultCity;
const YEAR = platformConfig.defaultYear;
const BASE_DATE = platformConfig.defaultBaseDate;

const STATUS_STEPS = platformConfig.coldStart.statusSteps;
const TIMELINE_ITEMS = platformConfig.frontend.timelineItems;

function buildTimestamp(hourIndex) {
  const hh = String(hourIndex).padStart(2, '0');
  return `${BASE_DATE}T${hh}:00:00Z`;
}

function splitHeadline(text) {
  return text.split('').map((char, index) => (
    <span className="headline-char" key={`${char}-${index}`}>
      {char === ' ' ? '\u00A0' : char}
    </span>
  ));
}

function computeAverageRisk(rows) {
  if (!rows.length) return 0;
  return rows.reduce((sum, row) => sum + row.p, 0) / rows.length;
}

function deriveWeatherContext(rows) {
  if (!rows.length) {
    return { rain: 0, soil: 0, cn: 0 };
  }
  const avgRisk = computeAverageRisk(rows);
  const avgUncertainty = rows.reduce((sum, row) => sum + row.u, 0) / rows.length;
  return {
    rain: Math.round(avgRisk * 100),
    soil: Math.round((1 - avgUncertainty) * 100),
    cn: Math.round(70 + avgRisk * 20),
  };
}

function riskColor(probability) {
  if (probability >= 0.7) return [255, 59, 48, 230];
  if (probability >= 0.4) return [255, 159, 10, 210];
  if (probability >= 0.15) return [255, 205, 64, 180];
  return [0, 148, 255, 110];
}

function confidenceColor(uncertainty) {
  if (uncertainty >= 0.18) return [149, 76, 233, 180];
  if (uncertainty >= 0.1) return [0, 184, 212, 160];
  return [108, 117, 125, 110];
}

function buildPredictionPoints(rows) {
  return rows.map((row) => {
    const [lat, lng] = cellToLatLng(row.h3);
    return {
      position: [lng, lat],
      weight: row.p,
      uncertainty: row.u,
      depth: row.d,
    };
  });
}

function buildAmbientPoints() {
  return Array.from({ length: 200 }, (_, index) => {
    const angle = (index / 200) * Math.PI * 2;
    const ring = index % 10;
    return {
      position: [
        platformConfig.map.heroLongitude + Math.cos(angle) * (0.2 + ring * 0.012),
        platformConfig.map.heroLatitude + Math.sin(angle) * (0.18 + ring * 0.01),
      ],
      radius: 650 + ring * 60,
    };
  });
}

function usePredictionController(targetHour) {
  const [rows, setRows] = useState([]);
  const [status, setStatus] = useState('idle');
  const [retryIn, setRetryIn] = useState(platformConfig.coldStart.retryInMs);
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
    const payload = {
      city: CITY,
      year: YEAR,
      target_timestamp: buildTimestamp(targetHour),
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
        setRetryIn(body.retry_in ?? platformConfig.coldStart.retryInMs);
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
  }, [targetHour]);

  return { rows, status, retryIn, countdown, refetch: fetchPrediction };
}

function HeroSection({ onExplore }) {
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
    <section className="hero-shell" ref={heroRef}>
      <div className="hero-card">
        <p className="eyebrow">{platformConfig.frontend.heroEyebrow}</p>
        <h1 className="hero-title">{splitHeadline('Urban Flood Intelligence')}</h1>
        <p className="hero-subline">
          Cloud-native flood intelligence orchestrated across Cloudflare Edge and a private Hugging Face inference engine.
        </p>
        <button className="hero-cta" type="button" onClick={onExplore}>
          Explore Live Forecast
          <span className="cta-shimmer" />
        </button>
      </div>
    </section>
  );
}

function ScrollStory() {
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
    <section className="story-shell" ref={sectionRef}>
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
  const statusStepSeconds = Math.max(
    Math.ceil(platformConfig.coldStart.defaultEstimatedTimeSeconds / STATUS_STEPS.length),
    1
  );
  const activeIndex = status === 'waking'
    ? Math.min(
        STATUS_STEPS.length - 1,
        Math.floor((platformConfig.coldStart.defaultEstimatedTimeSeconds - countdown) / statusStepSeconds)
      )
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
          <div className="cold-network">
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

function Dashboard({ rows, targetHour, setTargetHour, onSave, status }) {
  const predictionPoints = useMemo(() => buildPredictionPoints(rows), [rows]);
  const weather = useMemo(() => deriveWeatherContext(rows), [rows]);
  const avgRisk = useMemo(() => computeAverageRisk(rows), [rows]);
  const [showConfidence, setShowConfidence] = useState(false);

  const layers = useMemo(() => {
    const baseLayers = [
      new ScatterplotLayer({
        id: 'risk-points',
        data: predictionPoints,
        getPosition: (d) => d.position,
        getRadius: (d) => 140 + d.weight * 1600,
        radiusUnits: 'meters',
        getFillColor: (d) => riskColor(d.weight),
        getLineColor: [255, 255, 255, 40],
        lineWidthMinPixels: 1,
        opacity: 0.82,
        stroked: true,
        filled: true,
      }),
    ];
    if (showConfidence) {
      baseLayers.push(
        new ScatterplotLayer({
          id: 'uncertainty-points',
          data: predictionPoints,
          getPosition: (d) => d.position,
          getRadius: (d) => 90 + d.uncertainty * 2600,
          radiusUnits: 'meters',
          getFillColor: (d) => confidenceColor(d.uncertainty),
          opacity: 0.35,
          stroked: false,
          filled: true,
        })
      );
    }
    return baseLayers;
  }, [predictionPoints, showConfidence]);

  return (
    <section className="dashboard-shell" id="dashboard">
      <div className="dashboard-map">
        <DeckGL
          views={new MapView({ repeat: true })}
          controller
          useDevicePixels={1.5}
          initialViewState={{
            longitude: platformConfig.map.centerLongitude,
            latitude: platformConfig.map.centerLatitude,
            zoom: platformConfig.map.dashboardZoom,
            pitch: platformConfig.map.dashboardPitch,
            bearing: platformConfig.map.dashboardBearing,
          }}
          layers={layers}
        >
          <Map
            mapboxAccessToken={MAPBOX_TOKEN}
            mapStyle="mapbox://styles/mapbox/light-v11"
            reuseMaps
          />
        </DeckGL>

        <div className="weather-pill">
          <span>Rain {weather.rain}mm/hr</span>
          <span>Soil Sat. {weather.soil}%</span>
          <span>CN {weather.cn}</span>
        </div>

        <motion.aside
          className="analytics-drawer"
          initial={{ x: '-100%' }}
          animate={{ x: 0 }}
          transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
        >
          <div className="drawer-card">
            <p className="eyebrow">City Risk Score</p>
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
            <div className="legend-list">
              <div><span className="risk-dot low" />Low Risk</div>
              <div><span className="risk-dot med" />Moderate</div>
              <div><span className="risk-dot high" />High Risk</div>
            </div>
            <label className="toggle-row">
              <span>Show AI Confidence</span>
              <input type="checkbox" checked={showConfidence} onChange={() => setShowConfidence((value) => !value)} />
            </label>
            <div className="metadata-chip">ST-GNN - GATv2 - 9-hop radius - Updated {String(targetHour).padStart(2, '0')}:00 IST</div>
            <button className="save-button" type="button" onClick={onSave} disabled={status !== 'ready'}>
              Save Current Map
            </button>
          </div>
        </motion.aside>

        <motion.div
          className="time-slider-shell"
          initial={{ y: '100%' }}
          animate={{ y: 0 }}
          transition={{ duration: 0.5, delay: 0.3, ease: [0.22, 1, 0.36, 1] }}
        >
          <div className="slider-header">
            <span>Forecast Timeline</span>
            <span>{buildTimestamp(targetHour).replace('T', ' ').replace(':00Z', ' UTC')}</span>
          </div>
          <input
            className="timeline-slider"
            type="range"
            min="0"
            max="23"
            step="1"
            value={targetHour}
            onChange={(event) => setTargetHour(Number(event.target.value))}
          />
          <div className="slider-labels">
            {[0, 3, 6, 9, 12, 15, 18, 21].map((hour) => (
              <span key={hour}>{String(hour).padStart(2, '0')}:00</span>
            ))}
          </div>
        </motion.div>
      </div>
    </section>
  );
}

function App() {
  const [targetHour, setTargetHour] = useState(platformConfig.defaultTargetHour);
  const [enteredDashboard, setEnteredDashboard] = useState(false);
  const [saveState, setSaveState] = useState('idle');
  const { rows, status, countdown } = usePredictionController(targetHour);
  const ambientPoints = useMemo(() => buildAmbientPoints(), []);
  const globeLayers = useMemo(
    () => [
      new ScatterplotLayer({
        id: 'ambient-points',
        data: ambientPoints,
        getPosition: (d) => d.position,
        getRadius: (d) => d.radius,
        radiusUnits: 'meters',
        getFillColor: [255, 255, 255, 72],
        opacity: 0.65,
      }),
    ],
    [ambientPoints]
  );

  const handleExplore = () => {
    setEnteredDashboard(true);
    document.getElementById('dashboard')?.scrollIntoView({ behavior: 'smooth' });
  };

  const handleSave = async () => {
    setSaveState('saving');
    try {
      const response = await fetch(`${API_BASE}/api/maps`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          city: CITY,
          year: YEAR,
          target_timestamp: buildTimestamp(targetHour),
          avg_risk: computeAverageRisk(rows),
          prediction_rows: rows,
        }),
      });
      if (!response.ok) {
        throw new Error('Save failed');
      }
      setSaveState('saved');
    } catch (error) {
      console.error(error);
      setSaveState('error');
    } finally {
      window.setTimeout(() => setSaveState('idle'), 2400);
    }
  };

  return (
    <div className="app-shell">
      <DeckGL
        className="hero-globe"
        layers={globeLayers}
        views={new MapView({ repeat: true })}
        controller={false}
        initialViewState={{
          longitude: platformConfig.map.heroLongitude,
          latitude: platformConfig.map.heroLatitude,
          zoom: platformConfig.map.heroZoom,
          pitch: platformConfig.map.heroPitch,
          bearing: platformConfig.map.heroBearing,
        }}
      />
      <HeroSection onExplore={handleExplore} />
      <ScrollStory />
      <Dashboard rows={rows} targetHour={targetHour} setTargetHour={setTargetHour} onSave={handleSave} status={status} />
      <ColdStartOverlay status={status} countdown={countdown} />
      {enteredDashboard && saveState !== 'idle' ? (
        <div className={`toast toast-${saveState}`}>
          {saveState === 'saving' ? 'Saving map snapshot...' : saveState === 'saved' ? 'Map snapshot saved.' : 'Unable to save snapshot.'}
        </div>
      ) : null}
    </div>
  );
}

export default App;
