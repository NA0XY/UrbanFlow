import { useEffect, useRef, useState } from 'react';
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import './LandingPage.css';

gsap.registerPlugin(ScrollTrigger);

export default function LandingPage({ onExplore, transitioning }) {
  const [rainVal, setRainVal] = useState(0.0);
  const [soilVal, setSoilVal] = useState(58);
  const [cnVal, setCnVal] = useState(74);

  const [selectedCity, setSelectedCity] = useState('Bengaluru');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [scrubberPosition, setScrubberPosition] = useState(30); // percentage
  const [mapCycleState, setMapCycleState] = useState(0);

  const [nodeOpacity, setNodeOpacity] = useState(1);
  const [particles, setParticles] = useState([]);
  const [monsoonStreaks, setMonsoonStreaks] = useState([]);
  const [floatingNodes, setFloatingNodes] = useState([]);
  const [isDragging, setIsDragging] = useState(false);

  const trackRef = useRef(null);
  const landingPageRef = useRef(null);

  // Initialize particles & background visual arrays
  useEffect(() => {
    const particleList = [];
    for (let i = 0; i < 40; i++) {
      particleList.push({
        id: i,
        left: `${Math.random() * 100}vw`,
        delay: `${Math.random() * 2.5}s`,
        duration: `${1.2 + Math.random() * 1.3}s`,
        opacity: 0.2 + Math.random() * 0.3
      });
    }
    setParticles(particleList);

    const rainStreaks = [];
    for (let i = 0; i < 25; i++) {
      rainStreaks.push({
        id: i,
        left: `${Math.random() * 100}%`,
        delay: `${Math.random() * 2}s`,
        duration: `${0.8 + Math.random() * 0.6}s`,
        opacity: 0.12 + Math.random() * 0.18
      });
    }
    setMonsoonStreaks(rainStreaks);

    const fNodes = [];
    for (let i = 0; i < 12; i++) {
      fNodes.push({
        id: i,
        left: `${Math.random() * 100}%`,
        top: `${Math.random() * 100}%`,
        size: `${Math.random() * 4 + 4}px`,
        delay: `${Math.random() * -20}s`,
        duration: `${15 + Math.random() * 15}s`,
        color: Math.random() > 0.5 ? 'var(--color-cyan)' : 'var(--color-amber)'
      });
    }
    setFloatingNodes(fNodes);
  }, []);

  // IntersectionObserver for reveal animations
  useEffect(() => {
    const observerOptions = {
      root: null,
      rootMargin: '0px -8% -8% 0px',
      threshold: 0.1
    };

    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
        }
      });
    }, observerOptions);

    if (landingPageRef.current) {
      landingPageRef.current.querySelectorAll('.animate-section').forEach(section => {
        observer.observe(section);
      });
    }

    return () => {
      observer.disconnect();
    };
  }, []);

  // GSAP scroll animations
  useEffect(() => {
    if (!landingPageRef.current) return;

    // 1. Parallax background scrolling for sticky sections
    const stickyPanels = landingPageRef.current.querySelectorAll('.sticky-panel');
    const scrollTriggers = [];

    stickyPanels.forEach(panel => {
      const tween = gsap.fromTo(panel,
        { backgroundPositionY: "35%" },
        {
          backgroundPositionY: "65%",
          ease: "none",
          scrollTrigger: {
            trigger: panel,
            start: "top bottom",
            end: "bottom top",
            scrub: true
          }
        }
      );
      scrollTriggers.push(tween);
    });

    // 2. Custom staggered reveals for each section
    const sections = landingPageRef.current.querySelectorAll('.animate-section');
    sections.forEach(section => {
      const amberRule = section.querySelector('.amber-rule');
      const reveals = section.querySelectorAll('.animate-reveal');

      const tl = gsap.timeline({
        scrollTrigger: {
          trigger: section,
          start: "top 75%",
          toggleActions: "play none none none"
        }
      });

      if (amberRule) {
        tl.fromTo(amberRule, { width: 0 }, { width: 60, duration: 0.8, ease: "power2.out" });
      }

      if (reveals.length > 0) {
        tl.fromTo(reveals, 
          { opacity: 0, y: 35 }, 
          { 
            opacity: 1, 
            y: 0, 
            duration: 1.0, 
            stagger: 0.15, 
            ease: "power3.out" 
          }, 
          amberRule ? "-=0.4" : "0"
        );
      }
    });

    // 3. Draw-in animation for the GNN SVG nodes and edges
    const gnnSection = landingPageRef.current.querySelector('#intelligence-layer');
    if (gnnSection) {
      gsap.fromTo(gnnSection.querySelectorAll('.graph-node'),
        { scale: 0, opacity: 0 },
        {
          scale: 1,
          opacity: 1,
          duration: 0.8,
          stagger: 0.05,
          ease: "back.out(1.7)",
          scrollTrigger: {
            trigger: gnnSection,
            start: "top 60%"
          }
        }
      );
    }

    return () => {
      // Clean up GSAP triggers
      ScrollTrigger.getAll().forEach(t => t.kill());
    };
  }, []);

  // Weather counters simulation
  useEffect(() => {
    let rain = 0.0;
    let rainDirection = 1;
    const interval = setInterval(() => {
      rain += rainDirection * 0.4;
      if (rain >= 14.0) {
        rain = 14.0;
        rainDirection = -1;
      } else if (rain <= 0.0) {
        rain = 0.0;
        rainDirection = 1;
      }
      setRainVal(Number(rain.toFixed(1)));
      
      const soil = 62 + Math.sin(Date.now() * 0.0006) * 4;
      setSoilVal(Math.round(soil));
      
      const cn = 74 + (Math.random() > 0.96 ? (Math.random() - 0.5) * 2 : 0);
      setCnVal(Math.round(cn));
    }, 200);
    return () => clearInterval(interval);
  }, []);

  // Node toggle cycle
  useEffect(() => {
    const interval = setInterval(() => {
      setMapCycleState(prev => (prev === 0 ? 1 : 0));
    }, 3000);
    return () => clearInterval(interval);
  }, []);

  // Dragging event handlers for scrubber
  useEffect(() => {
    if (!isDragging) return;

    const handleMouseMove = (e) => {
      updatePosition(e.clientX);
    };

    const handleTouchMove = (e) => {
      if (e.touches.length > 0) {
        updatePosition(e.touches[0].clientX);
      }
    };

    const handleMouseUp = () => {
      setIsDragging(false);
    };

    const updatePosition = (clientX) => {
      if (!trackRef.current) return;
      const rect = trackRef.current.getBoundingClientRect();
      let percentage = ((clientX - rect.left) / rect.width) * 100;
      percentage = Math.max(0, Math.min(100, percentage));
      setScrubberPosition(percentage);
    };

    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
    window.addEventListener('touchmove', handleTouchMove);
    window.addEventListener('touchend', handleMouseUp);

    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
      window.removeEventListener('touchmove', handleTouchMove);
      window.removeEventListener('touchend', handleMouseUp);
    };
  }, [isDragging]);

  const handleMouseDown = (e) => {
    setIsDragging(true);
    e.preventDefault();
  };

  const handleTouchStart = (e) => {
    setIsDragging(true);
  };

  const selectCity = (city) => {
    setNodeOpacity(0.15);
    setTimeout(() => {
      setSelectedCity(city);
      setNodeOpacity(1);
    }, 300);
  };

  // Helper function to get node classes dynamically for the showcase map
  const getNodeClass = (index) => {
    // Indices for dynNode1 and dynNode2 (index 12 and 15)
    if (index === 12 && !isDragging) {
      return mapCycleState === 0 ? 'node-mod' : 'node-low';
    }
    if (index === 15 && !isDragging) {
      return mapCycleState === 0 ? 'node-high' : 'node-mod';
    }

    // Dynamic based on city name length and scrubber percentage
    const seed = selectedCity.length + index;
    const val = (seed * 7 + 11 + scrubberPosition * 0.08) % 3;
    if (val < 1.0) {
      return 'node-low';
    } else if (val < 2.0) {
      return 'node-mod';
    } else {
      return 'node-high';
    }
  };

  return (
    <div className={`landing-page-wrapper ${transitioning ? "landing-page-transitioning" : ""}`} ref={landingPageRef}>
      {/* RENDER BODY */}
      {/* Brand watermark */}
  <header className="brand-logo">URBANFLOW</header>

  {/* ① HERO — Starry Background with Earth Curve */}
  <section id="hero" className="viewport-panel animate-section">
    {/* Holographic Sky HUD overlays */}
    <div className="hero-hud-left">
      <div className="hud-tag">STATUS // ACTIVE</div>
      <div className="hud-line">SYSTEM: GATv2 ST-GNN</div>
      <div className="hud-line">GRID: 15,548 H3 HEXES</div>
    </div>
    <div className="hero-hud-right">
      <div className="hud-tag">GRID // TARGET</div>
      <div className="hud-line">COORD: 12.97° N, 77.59° E</div>
      <div className="hud-line">LEAD: +3 H</div>
    </div>
    {/* Cosmic GNN Network Grid Background */}
    <div className="cosmic-network-grid">
      <svg viewBox="0 0 1000 1000" xmlns="http://www.w3.org/2000/svg">
        <circle cx="500" cy="500" r="150" className="cosmic-ring" />
        <circle cx="500" cy="500" r="300" className="cosmic-ring" />
        <circle cx="500" cy="500" r="450" className="cosmic-ring" />
        
        <line x1="500" y1="500" x2="350" y2="350" className="cosmic-line" />
        <line x1="500" y1="500" x2="650" y2="350" className="cosmic-line" />
        <line x1="500" y1="500" x2="350" y2="650" className="cosmic-line" />
        <line x1="500" y1="500" x2="650" y2="650" className="cosmic-line" />
        <line x1="350" y1="350" x2="650" y2="350" className="cosmic-line" />
        <line x1="350" y1="650" x2="650" y2="650" className="cosmic-line" />

        <circle cx="500" cy="500" r="6" className="cosmic-node" />
        <circle cx="350" cy="350" r="4" className="cosmic-node" />
        <circle cx="650" cy="350" r="4" className="cosmic-node" />
        <circle cx="350" cy="650" r="4" className="cosmic-node" />
        <circle cx="650" cy="650" r="4" className="cosmic-node" />
        <circle cx="500" cy="200" r="5" className="cosmic-node" />
        <circle cx="500" cy="800" r="5" className="cosmic-node" />
        <circle cx="200" cy="500" r="5" className="cosmic-node" />
        <circle cx="800" cy="500" r="5" className="cosmic-node" />
      </svg>
    </div>
    {/* Glowing Sunrise rising behind Earth limb */}
    <div className="sun-glow"></div>
    <div className="sun-beam"></div>
    
    {/* Earth curve at the bottom */}
    <div className="earth-horizon-box"></div>
    {particles.map(p => (
      <div key={p.id} className="rain-particle" style={{ left: p.left, animationDelay: p.delay, animationDuration: p.duration, opacity: p.opacity }} />
    ))}
    
    {/* Vertical scroll indicator on the left */}
    <div className="scroll-indicator-left">
      <span className="scroll-text">SCROLL</span>
      <div className="scroll-line-container">
        <div className="scroll-dot"></div>
      </div>
    </div>
    
    <div className="content-container text-block-center hero-content">
      <h1 className="hero-title animate-reveal delay-1">Urban<br />Flow</h1>
      <p className="hero-subtag animate-reveal delay-2">Urban Flood Prediction Intelligence</p>
      <p className="hero-desc animate-reveal delay-3">
        A spatio-temporal graph neural network (GATv2 + GRU) forecasts flooding 3 hours ahead across 15,548 H3 hexagons of Bengaluru, linked by the way water flows downhill. It reads the rain, the soil and the water already on the ground — hour by hour.
      </p>
    </div>
  </section>

  {/* ② STICKY PANEL — "The City Doesn't Know It's About to Flood" */}
  <section id="seconds-count" className="viewport-panel sticky-panel animate-section">
    <div className="content-container sticky-split-container">
      <div className="text-block-left">
        <div className="amber-rule animate-reveal delay-1"></div>
        <h2 className="headline-large animate-reveal delay-2">THE CITY<br />DOESN'T KNOW</h2>
        <p className="body-desc-light animate-reveal delay-3">
          Every year, Indian cities lose billions to flooding that could have been predicted. UrbanFlow watches the sky, reads the soil, and maps the risk — hours before the first drain overflows.
        </p>
      </div>

      <div className="side-graphic-box right animate-reveal delay-3">
        <div className="hologram-card">
          <div className="card-header">CASCADE SIMULATOR</div>
          <svg className="cascade-svg" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">
            <line x1="100" y1="30" x2="50" y2="100" className="cascade-edge" />
            <line x1="100" y1="30" x2="150" y2="100" className="cascade-edge" />
            <line x1="50" y1="100" x2="50" y2="170" className="cascade-edge" />
            <line x1="150" y1="100" x2="150" y2="170" className="cascade-edge" />
            <line x1="50" y1="100" x2="100" y2="170" className="cascade-edge" />
            <line x1="150" y1="100" x2="100" y2="170" className="cascade-edge" />

            <circle r="3.5" className="cascade-pulse-dot" style={{ animationDelay: '0s' }}><animateMotion dur="2.5s" repeatCount="indefinite" path="M100,30 L50,100 L50,170" /></circle>
            <circle r="3.5" className="cascade-pulse-dot" style={{ animationDelay: '0.8s' }}><animateMotion dur="2.5s" repeatCount="indefinite" path="M100,30 L150,100 L150,170" /></circle>
            <circle r="3.5" className="cascade-pulse-dot" style={{ animationDelay: '1.6s' }}><animateMotion dur="2.5s" repeatCount="indefinite" path="M50,100 L100,170" /></circle>

            <circle cx="100" cy="30" r="8" className="cascade-node root" />
            <circle cx="50" cy="100" r="6" className="cascade-node leaf" />
            <circle cx="150" cy="100" r="6" className="cascade-node leaf" />
            <circle cx="50" cy="170" r="5" className="cascade-node leaf" />
            <circle cx="100" cy="170" r="6" className="cascade-node sink" />
            <circle cx="150" cy="170" r="5" className="cascade-node leaf" />
          </svg>
          <div className="card-footer">DOWNHILL FLOW // 339 LAKES STORE WATER</div>
        </div>
      </div>
    </div>
  </section>

  {/* ③ DATA SCIENCE SECTION — "The Intelligence Behind the Map" */}
  <section id="intelligence-layer" className="animate-section">
    <div className="content-container">
      <div className="text-block-center">
        <span className="section-tag animate-reveal">THE INTELLIGENCE LAYER</span>
        <h2 className="science-title animate-reveal delay-1">Graph Neural Networks<br />Meet the Monsoon</h2>
      </div>
      
      <div className="grid-split">
        {/* Stats list */}
        <div className="stats-grid-3">
          <div className="stat-card animate-reveal delay-1">
            <h3 className="stat-number-cyan">ST-GNN</h3>
            <p className="stat-desc">Spatio-Temporal Graph Neural Network forecasts flood risk 3 hours ahead across a downhill surface-flow graph of H3 hexagons.</p>
          </div>
          <div className="stat-card animate-reveal delay-2">
            <h3 className="stat-number-cyan">GATv2 + GRU</h3>
            <p className="stat-desc">Graph attention (GATv2) layers learn how water moves between neighbouring hexagons; a GRU reads the last 12 hours of weather and simulated water depth.</p>
          </div>
          <div className="stat-card animate-reveal delay-3">
            <h3 className="stat-number-cyan">2-hop radius</h3>
            <p className="stat-desc">Two GATv2 layers let each hexagon draw on neighbours up to two hops away along 92,250 downhill flow edges.</p>
          </div>
        </div>
        
        {/* Graph visualizer */}
        <div className="graph-visual-wrapper animate-reveal delay-2">
          <svg className="graph-svg" viewBox="0 0 600 300" xmlns="http://www.w3.org/2000/svg">
            <defs>
              {/* Grid pattern */}
              <pattern id="grid-dot" x="0" y="0" width="20" height="20" patternUnits="userSpaceOnUse">
                <circle cx="2" cy="2" r="1" fill="rgba(0, 240, 255, 0.15)" />
              </pattern>
              <filter id="glow-low" x="-30%" y="-30%" width="160%" height="160%">
                <feGaussianBlur stdDeviation="3" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
              <filter id="glow-mod" x="-30%" y="-30%" width="160%" height="160%">
                <feGaussianBlur stdDeviation="4" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
              <filter id="glow-high" x="-30%" y="-30%" width="160%" height="160%">
                <feGaussianBlur stdDeviation="5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>
            
            {/* Background grid pattern */}
            <rect width="600" height="300" fill="url(#grid-dot)" />
            
            {/* Corner boundary markings */}
            <path d="M 15 25 L 15 15 L 25 15" stroke="rgba(0, 240, 255, 0.3)" strokeWidth="1.2" fill="none" />
            <path d="M 575 15 L 585 15 L 585 25" stroke="rgba(0, 240, 255, 0.3)" strokeWidth="1.2" fill="none" />
            <path d="M 15 275 L 15 285 L 25 285" stroke="rgba(0, 240, 255, 0.3)" strokeWidth="1.2" fill="none" />
            <path d="M 575 285 L 585 285 L 585 275" stroke="rgba(0, 240, 255, 0.3)" strokeWidth="1.2" fill="none" />
            
            {/* Infographic Technical Labels */}
            <text x="32" y="22" fontFamily="var(--font-body)" fontSize="7.5" fontWeight="500" fill="rgba(0, 240, 255, 0.55)" letterSpacing="0.1em">ST-GNN MODEL STACK // LATENT VECTOR SPACE</text>
            <text x="568" y="22" fontFamily="var(--font-body)" fontSize="7" fill="rgba(255, 255, 255, 0.3)" textAnchor="end" letterSpacing="0.12em">88,518 PARAMS // GATV2_2_HOP</text>
            <text x="32" y="278" fontFamily="var(--font-body)" fontSize="7" fill="rgba(255, 255, 255, 0.35)" letterSpacing="0.08em">SYSTEM CONDUIT STATUS: ACTIVE</text>
            
            {/* Connection edges */}
            <line x1="80" y1="150" x2="160" y2="90" className="graph-edge edge-1" />
            <line x1="160" y1="90" x2="260" y2="100" className="graph-edge edge-2" />
            <line x1="160" y1="90" x2="200" y2="200" className="graph-edge edge-3" />
            <line x1="80" y1="150" x2="200" y2="200" className="graph-edge edge-4" />
            <line x1="200" y1="200" x2="320" y2="220" className="graph-edge edge-5" />
            <line x1="260" y1="100" x2="380" y2="80" className="graph-edge edge-6" />
            <line x1="260" y1="100" x2="320" y2="220" className="graph-edge edge-7" />
            <line x1="380" y1="80" x2="480" y2="130" className="graph-edge edge-8" />
            <line x1="320" y1="220" x2="440" y2="230" className="graph-edge edge-9" />
            <line x1="480" y1="130" x2="440" y2="230" className="graph-edge edge-10" />
            <line x1="480" y1="130" x2="520" y2="160" className="graph-edge edge-11" />
            <line x1="440" y1="230" x2="520" y2="160" className="graph-edge edge-12" />

            {/* Animated data pulses */}
            <line x1="80" y1="150" x2="160" y2="90" className="graph-edge-pulse" style={{ animationDelay: '0s' }} />
            <line x1="160" y1="90" x2="260" y2="100" className="graph-edge-pulse" style={{ animationDelay: '0.4s' }} />
            <line x1="160" y1="90" x2="200" y2="200" className="graph-edge-pulse" style={{ animationDelay: '0.8s' }} />
            <line x1="80" y1="150" x2="200" y2="200" className="graph-edge-pulse" style={{ animationDelay: '0.2s' }} />
            <line x1="200" y1="200" x2="320" y2="220" className="graph-edge-pulse" style={{ animationDelay: '1.2s' }} />
            <line x1="260" y1="100" x2="380" y2="80" className="graph-edge-pulse" style={{ animationDelay: '0.6s' }} />
            <line x1="260" y1="100" x2="320" y2="220" className="graph-edge-pulse" style={{ animationDelay: '1s' }} />
            <line x1="380" y1="80" x2="480" y2="130" className="graph-edge-pulse" style={{ animationDelay: '1.4s' }} />
            <line x1="320" y1="220" x2="440" y2="230" className="graph-edge-pulse" style={{ animationDelay: '1.6s' }} />
            <line x1="480" y1="130" x2="440" y2="230" className="graph-edge-pulse" style={{ animationDelay: '0.9s' }} />
            <line x1="480" y1="130" x2="520" y2="160" className="graph-edge-pulse" style={{ animationDelay: '1.8s' }} />
            <line x1="440" y1="230" x2="520" y2="160" className="graph-edge-pulse" style={{ animationDelay: '2.2s' }} />

            {/* Intersections (Nodes) */}
            <circle cx="80" cy="150" r="4.5" className="graph-node node-low" />
            <circle cx="160" cy="90" r="4.5" className="graph-node node-low" />
            <circle cx="520" cy="160" r="4.5" className="graph-node node-low" />

            <circle cx="200" cy="200" r="4.5" className="graph-node node-mod" />
            <circle cx="260" cy="100" r="4.5" className="graph-node node-mod" />
            <circle cx="480" cy="130" r="4.5" className="graph-node node-mod" />

            <circle cx="320" cy="220" r="4.5" className="graph-node node-high" />
            <circle cx="380" cy="80" r="4.5" className="graph-node node-high" />
            <circle cx="440" cy="230" r="4.5" className="graph-node node-high" />
          </svg>
        </div>
      </div>
    </div>
  </section>

  <section id="reading-rain" className="viewport-panel sticky-panel animate-section">
    {/* Slanted Monsoon Rain overlay */}
    <div className="monsoon-rain-overlay">
      {monsoonStreaks.map(s => (
        <div key={s.id} className="monsoon-streak" style={{ left: s.left, animationDelay: s.delay, animationDuration: s.duration, opacity: s.opacity }} />
      ))}
    </div>
    <div className="content-container sticky-split-container">
      <div className="side-graphic-box left animate-reveal delay-3">
        <div className="telemetry-gauge-cluster">
          {/* Gauge 1: Rain */}
          <div className="hud-gauge-card">
            <svg className="hud-circular-gauge" viewBox="0 0 100 100">
              <circle cx="50" cy="50" r="40" className="gauge-bg" />
              <circle cx="50" cy="50" r="40" className="gauge-fill rain" style={{ strokeDashoffset: 251.2 - (251.2 * rainVal) / 14 }} />
              <text x="50" y="55" className="gauge-value">{rainVal}</text>
            </svg>
            <span className="gauge-label">RAIN (mm/h)</span>
          </div>

          {/* Gauge 2: Soil */}
          <div className="hud-gauge-card">
            <svg className="hud-circular-gauge" viewBox="0 0 100 100">
              <circle cx="50" cy="50" r="40" className="gauge-bg" />
              <circle cx="50" cy="50" r="40" className="gauge-fill soil" style={{ strokeDashoffset: 251.2 - (251.2 * soilVal) / 100 }} />
              <text x="50" y="55" className="gauge-value">{soilVal}%</text>
            </svg>
            <span className="gauge-label">SOIL SAT.</span>
          </div>

          {/* Gauge 3: CN */}
          <div className="hud-gauge-card">
            <svg className="hud-circular-gauge" viewBox="0 0 100 100">
              <circle cx="50" cy="50" r="40" className="gauge-bg" />
              <circle cx="50" cy="50" r="40" className="gauge-fill cn" style={{ strokeDashoffset: 251.2 - (251.2 * (cnVal - 50)) / 50 }} />
              <text x="50" y="55" className="gauge-value">{cnVal}</text>
            </svg>
            <span className="gauge-label">CURVE NUM.</span>
          </div>
        </div>
      </div>

      <div className="text-block-right">
        <span className="section-tag animate-reveal delay-1">HOURLY INPUTS</span>
        <h2 className="display-data-readout animate-reveal delay-2">
          {rainVal}mm/hr.<br />
          Soil Sat. {soilVal}%.<br />
          CN {cnVal}.
        </h2>
        <p className="body-desc-light animate-reveal delay-3">
          Three numbers tell the story of flood risk. Rainfall rate. Soil saturation. Curve number. UrbanFlow takes them hourly from Open-Meteo, adds antecedent rain and the simulated water depth, feeds them into the graph, and forecasts risk for every hexagon in the city — 3 hours ahead.
        </p>
      </div>
    </div>
  </section>

  {/* ⑤ RISK MAP SHOWCASE — "The Map That Warns You" */}
  <section id="risk-map-section" className="animate-section">
    <div className="content-container">
      <h2 className="map-section-headline animate-reveal">THE MAP THAT WARNS YOU</h2>
      
      {/* Dashboard Layout Wrapper with Side HUDs to fill space */}
      <div className="dashboard-layout-wrapper">
        {/* Left Floating HUD Widget */}
        <div className="hud-floating-status animate-reveal delay-2">
          <div className="status-indicator">
            <span className="status-pulse-bulb danger"></span>
            <span className="status-title">ALERT LEVEL: HIGH</span>
          </div>
          <div className="status-data-line">RAIN_RATE: {rainVal}mm/h</div>
          <div className="status-data-line">SOIL_SAT: {soilVal}%</div>
          <div className="status-data-line">LEAD_TIME: 3H</div>
          <div className="status-data-line" style={{ color: "var(--color-amber)", marginTop: "0.25rem" }}>SYS_PING: 14ms</div>
        </div>

        {/* Dashboard UI Frame */}
        <div className="map-dashboard animate-reveal delay-1">
          {/* Sidebar Controls */}
          <div className="map-sidebar">
            <div>
              <h4 className="sidebar-block-title">Active Region</h4>
              <div className="city-select-wrapper">
                <div className="city-select-box" id="city-dropdown-trigger" onClick={(e) => { setDropdownOpen(!dropdownOpen); e.stopPropagation(); }}>
                  <span id="current-city-name">{selectedCity}</span>
                  <span style={{ fontSize: "0.6rem", opacity: 0.7 }}>▼</span>
                </div>
                <div className={`city-dropdown-menu ${dropdownOpen ? "show" : ""}`} id="city-dropdown-menu" onMouseLeave={() => setDropdownOpen(false)}>
                  <div className={`city-dropdown-item ${selectedCity === "Bengaluru" ? "active" : ""}`} onClick={() => selectCity("Bengaluru")}>Bengaluru</div>
                  <div className={`city-dropdown-item ${selectedCity === "Delhi" ? "active" : ""}`} onClick={() => selectCity("Delhi")}>Delhi</div>
                  <div className={`city-dropdown-item ${selectedCity === "Mumbai" ? "active" : ""}`} onClick={() => selectCity("Mumbai")}>Mumbai</div>
                  <div className={`city-dropdown-item ${selectedCity === "Chennai" ? "active" : ""}`} onClick={() => selectCity("Chennai")}>Chennai</div>
                  <div className={`city-dropdown-item ${selectedCity === "Hyderabad" ? "active" : ""}`} onClick={() => selectCity("Hyderabad")}>Hyderabad</div>
                  <div className={`city-dropdown-item ${selectedCity === "Kolkata" ? "active" : ""}`} onClick={() => selectCity("Kolkata")}>Kolkata</div>
                </div>
              </div>
            </div>
            
            <div>
              <h4 className="sidebar-block-title">Risk Index</h4>
              <ul className="risk-legend-list">
                <li className="legend-item">
                  <span className="legend-color-dot low"></span>
                  <span>Low Risk</span>
                </li>
                <li className="legend-item">
                  <span className="legend-color-dot mod"></span>
                  <span>Moderate Risk</span>
                </li>
                <li className="legend-item">
                  <span className="legend-color-dot high"></span>
                  <span>High Risk</span>
                </li>
              </ul>
            </div>
            
            <div className="sidebar-model-info">
              <h4 className="sidebar-block-title">Model Attributes</h4>
              <p>GATv2 ST-GNN Architecture</p>
              <p>GATv2 + GRU layers</p>
              <p>2-hop radius · 3 h lead</p>
            </div>
            
            <button className="save-map-btn">Save Current Map</button>
          </div>
          
          {/* Map Panel */}
          <div className="map-display-area">
            <div className="map-grid-canvas-box">
              {/* Monospace GNN Telemetry HUD */}
              <div className="telemetry-hud-box">
                <div className="telemetry-header">GNN TELEMETRY // {selectedCity.toUpperCase()}_NET</div>
                <div className="telemetry-row">PROP_HOP_RADIUS: 2</div>
                <div className="telemetry-row">LEAD_TIME: 3H</div>
                <div className="telemetry-row">ACTIVE_NODES: {Math.round(24 * scrubberPosition * 0.008 + 4)}/24</div>
                <div className="telemetry-row">SCENARIO: TIME_{(12 * scrubberPosition * 0.01).toFixed(1)}H</div>
                <div className="telemetry-row">COV_VEC: [{(scrubberPosition * 0.075 + 0.15).toFixed(3)}, {(soilVal * 0.004).toFixed(3)}, {(rainVal * 0.05).toFixed(3)}]</div>
                <div className="telemetry-row font-glow">SYSTEM_STATUS: COMPUTING</div>
              </div>

              <svg className="mock-grid-svg" viewBox="0 0 500 300" xmlns="http://www.w3.org/2000/svg">
                {/* Grid Roads */}
                <line x1="50" y1="0" x2="50" y2="300" className="mock-grid-line" />
                <line x1="120" y1="0" x2="120" y2="300" className="mock-grid-line" />
                <line x1="200" y1="0" x2="200" y2="300" className="mock-grid-line" />
                <line x1="280" y1="0" x2="280" y2="300" className="mock-grid-line" />
                <line x1="360" y1="0" x2="360" y2="300" className="mock-grid-line" />
                <line x1="450" y1="0" x2="450" y2="300" className="mock-grid-line" />
                
                <line x1="0" y1="50" x2="500" y2="50" className="mock-grid-line" />
                <line x1="0" y1="120" x2="500" y2="120" className="mock-grid-line" />
                <line x1="0" y1="190" x2="500" y2="190" className="mock-grid-line" />
                <line x1="0" y1="260" x2="500" y2="260" className="mock-grid-line" />
                
                {/* Animated traffic flow overlays */}
                <line x1="200" y1="0" x2="200" y2="300" className="mock-grid-line-flow" />
                <line x1="0" y1="190" x2="500" y2="190" className="mock-grid-line-flow" style={{ animationDelay: "-1.5s", animationDirection: "reverse" }} />
                <line x1="0" y1="120" x2="500" y2="120" className="mock-grid-line-flow" style={{ animationDelay: "-0.5s" }} />
                
                {/* Diagonal links */}
                <line x1="50" y1="50" x2="120" y2="120" className="mock-grid-line" strokeDasharray="4,4" />
                <line x1="280" y1="190" x2="360" y2="260" className="mock-grid-line" strokeDasharray="4,4" />
                
                {/* Intersection Nodes */}
                {/* Row 1 */}
                <circle cx="50" cy="50" r="5" className={`map-node ${getNodeClass(0)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="120" cy="50" r="5" className={`map-node ${getNodeClass(1)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="200" cy="50" r="5" className={`map-node ${getNodeClass(2)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="280" cy="50" r="5" className={`map-node ${getNodeClass(3)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="360" cy="50" r="5" className={`map-node ${getNodeClass(4)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="450" cy="50" r="5" className={`map-node ${getNodeClass(5)}`} style={{ opacity: nodeOpacity }} />
                
                {/* Row 2 */}
                <circle cx="50" cy="120" r="5" className={`map-node ${getNodeClass(6)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="120" cy="120" r="5" className={`map-node ${getNodeClass(7)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="200" cy="120" r="5" className={`map-node ${getNodeClass(8)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="280" cy="120" r="5" className={`map-node ${getNodeClass(9)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="360" cy="120" r="5" className={`map-node ${getNodeClass(10)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="450" cy="120" r="5" className={`map-node ${getNodeClass(11)}`} style={{ opacity: nodeOpacity }} />
                
                {/* Row 3 (Dynamic changing nodes) */}
                <circle cx="50" cy="190" r="5" className={`map-node ${getNodeClass(12)}`} id="node-dyn-1" />
                <circle cx="120" cy="190" r="5" className={`map-node ${getNodeClass(13)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="200" cy="190" r="5" className={`map-node ${getNodeClass(14)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="280" cy="190" r="5" className={`map-node ${getNodeClass(15)}`} id="node-dyn-2" />
                <circle cx="360" cy="190" r="5" className={`map-node ${getNodeClass(16)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="450" cy="190" r="5" className={`map-node ${getNodeClass(17)}`} style={{ opacity: nodeOpacity }} />
                
                {/* Row 4 */}
                <circle cx="50" cy="260" r="5" className={`map-node ${getNodeClass(18)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="120" cy="260" r="5" className={`map-node ${getNodeClass(19)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="200" cy="260" r="5" className={`map-node ${getNodeClass(20)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="280" cy="260" r="5" className={`map-node ${getNodeClass(21)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="360" cy="260" r="5" className={`map-node ${getNodeClass(22)}`} style={{ opacity: nodeOpacity }} />
                <circle cx="450" cy="260" r="5" className={`map-node ${getNodeClass(23)}`} style={{ opacity: nodeOpacity }} />
              </svg>
            </div>
            
            {/* Forecast Timeline Scrubber */}
            <div className="timeline-scrubber-box">
              <h4 className="sidebar-block-title" style={{ marginBottom: "0.25rem" }}>Forecast Timeline</h4>
              <div className="timeline-scrubber-track" ref={trackRef}>
                <div className="timeline-progress-bar" id="timeline-progress" style={{ width: `${scrubberPosition}%` }}></div>
                <div className="timeline-scrubber-handle" id="timeline-handle" style={{ left: `${scrubberPosition}%` }} onMouseDown={handleMouseDown} onTouchStart={handleTouchStart}></div>
              </div>
              <div className="timeline-labels">
                <span>00:00</span>
                <span>03:00</span>
                <span>06:00</span>
                <span>09:00</span>
                <span>12:00</span>
                <span>15:00</span>
              </div>
            </div>
          </div>
        </div>

        {/* Right Floating HUD Widget */}
        <div className="hud-floating-logs animate-reveal delay-3">
          <div className="logs-header">LIVE CONSOLE STREAM</div>
          <div className="logs-line">&gt; GNN_API_FEED: OK</div>
          <div className="logs-line">&gt; MODEL: GATV2 + GRU</div>
          <div className="logs-line">&gt; REGION: {selectedCity.toUpperCase()}</div>
          <div className="logs-line blinking-cursor">&gt; COMPILING VECTORS...</div>
        </div>
      </div>
      
      <p className="map-caption">"UrbanFlow's risk overlay updates hourly. Green means safe. Amber means watch. Red means act."</p>
    </div>
  </section>

  <section id="six-cities" className="viewport-panel sticky-panel animate-section">
    {/* Floating background GNN nodes */}
    <div className="floating-nodes-overlay">
      {floatingNodes.map(n => (
        <div key={n.id} className="bg-floating-node" style={{ 
          left: n.left, 
          top: n.top, 
          width: n.size, 
          height: n.size, 
          backgroundColor: n.color,
          color: n.color,
          animationDelay: n.delay,
          animationDuration: n.duration
        }} />
      ))}
    </div>
    <div className="content-container text-block-center">
      <h2 className="display-title animate-reveal delay-1">BENGALURU TODAY.<br />MORE CITIES NEXT.</h2>
      
      <div className="cities-text-grid animate-reveal delay-2">
        <div className="city-grid-item">Bengaluru</div>
        <div className="city-grid-item">Delhi</div>
        <div className="city-grid-item">Mumbai</div>
        <div className="city-grid-item">Chennai</div>
        <div className="city-grid-item">Hyderabad</div>
        <div className="city-grid-item">Kolkata</div>
      </div>
      
      <p className="body-desc-light animate-reveal delay-3" style={{ maxWidth: "600px", margin: "0 auto" }}>
        Every city has a unique terrain, rainfall pattern, and soil profile. UrbanFlow is built and trained for Bengaluru today; each further city needs its own graph and its own training before it can be forecast.
      </p>
    </div>
  </section>

  {/* ⑦ ARCHITECTURE SECTION — "How the System Thinks" */}
  <section id="system-architecture" className="animate-section">
    <h2 className="arch-title animate-reveal">How the System Thinks</h2>
    
    {/* Flow Pipeline */}
    <div className="pipeline-wrapper animate-reveal delay-1">
      <div className="pipeline-row">
        {/* Node 1 */}
        <div className="pipeline-node">
          <span className="node-label">Open-Meteo Weather</span>
        </div>
        
        {/* Connector */}
        <svg className="conn-svg horizontal" viewBox="0 0 50 20">
          <line x1="0" y1="10" x2="50" y2="10" className="pipeline-flow-line" />
        </svg>
        <svg className="conn-svg vertical" viewBox="0 0 20 40">
          <line x1="10" y1="0" x2="10" y2="40" className="pipeline-flow-line" />
        </svg>

        {/* Node 2 */}
        <div className="pipeline-node">
          <span className="node-label">Soil Sat. Data</span>
        </div>
        
        {/* Connector */}
        <svg className="conn-svg horizontal" viewBox="0 0 50 20">
          <line x1="0" y1="10" x2="50" y2="10" className="pipeline-flow-line" />
        </svg>
        <svg className="conn-svg vertical" viewBox="0 0 20 40">
          <line x1="10" y1="0" x2="10" y2="40" className="pipeline-flow-line" />
        </svg>

        {/* Node 3 */}
        <div className="pipeline-node">
          <span className="node-label">Downhill Hex Graph</span>
        </div>
        
        {/* Connector */}
        <svg className="conn-svg horizontal" viewBox="0 0 50 20">
          <line x1="0" y1="10" x2="50" y2="10" className="pipeline-flow-line" />
        </svg>
        <svg className="conn-svg vertical" viewBox="0 0 20 40">
          <line x1="10" y1="0" x2="10" y2="40" className="pipeline-flow-line" />
        </svg>

        {/* Node 4 */}
        <div className="pipeline-node" style={{ borderColor: "var(--color-amber)" }}>
          <span className="node-label">GATv2 ST-GNN</span>
        </div>
        
        {/* Connector */}
        <svg className="conn-svg horizontal" viewBox="0 0 50 20">
          <line x1="0" y1="10" x2="50" y2="10" className="pipeline-flow-line" />
        </svg>
        <svg className="conn-svg vertical" viewBox="0 0 20 40">
          <line x1="10" y1="0" x2="10" y2="40" className="pipeline-flow-line" />
        </svg>

        {/* Node 5 */}
        <div className="pipeline-node">
          <span className="node-label">3 h Flood Risk</span>
        </div>
        
        {/* Connector */}
        <svg className="conn-svg horizontal" viewBox="0 0 50 20">
          <line x1="0" y1="10" x2="50" y2="10" className="pipeline-flow-line" />
        </svg>
        <svg className="conn-svg vertical" viewBox="0 0 20 40">
          <line x1="10" y1="0" x2="10" y2="40" className="pipeline-flow-line" />
        </svg>

        {/* Node 6 */}
        <div className="pipeline-node">
          <span className="node-label">Replay Map</span>
        </div>
      </div>
    </div>
    
    {/* Tech Stack Grid */}
    <div className="tech-stack-grid animate-reveal delay-2">
      <div className="stack-cell">
        <h4 className="stack-name">PyTorch</h4>
        <p className="stack-purpose">ST-GNN Model Training</p>
      </div>
      <div className="stack-cell">
        <h4 className="stack-name">FastAPI</h4>
        <p className="stack-purpose">Backend + Storm Replay API</p>
      </div>
      <div className="stack-cell">
        <h4 className="stack-name">React + deck.gl</h4>
        <p className="stack-purpose">Frontend Map Dashboard</p>
      </div>
      <div className="stack-cell">
        <h4 className="stack-name">Open-Meteo API</h4>
        <p className="stack-purpose">Hourly Weather, 2003–2025</p>
      </div>
      <div className="stack-cell">
        <h4 className="stack-name">DEM + OpenStreetMap</h4>
        <p className="stack-purpose">Downhill Flow Graph + Lakes</p>
      </div>
      <div className="stack-cell">
        <h4 className="stack-name">Docker</h4>
        <p className="stack-purpose">Full-stack Deployment</p>
      </div>
    </div>
  </section>

  {/* ⑧ CLOSING MANIFESTO — "The Flood Doesn't Wait. Neither Do We." */}
  <section id="manifesto" className="viewport-panel animate-section">
    <div className="content-container text-block-center manifesto-content">
      <h2 className="manifesto-title animate-reveal delay-1">THE FLOOD<br />DOESN'T WAIT.<br />NEITHER DO WE.</h2>
      <span className="manifesto-subtag animate-reveal delay-2">UrbanFlow — Urban Flood Prediction Intelligence</span>
      
      <div className="manifesto-links-group animate-reveal delay-3">
        <a href="#dashboard" className="manifesto-link" onClick={(e) => { e.preventDefault(); onExplore(); }}>Explore the Dashboard →</a>
        <a href="#" className="manifesto-link">Read the Research →</a>
      </div>
    </div>
    
    {/* Marquee Ticker */}
    <div className="ticker-wrap">
      <div className="ticker-content">
        <span>BENGALURU &nbsp;·&nbsp; DELHI &nbsp;·&nbsp; MUMBAI &nbsp;·&nbsp; CHENNAI &nbsp;·&nbsp; HYDERABAD &nbsp;·&nbsp; KOLKATA &nbsp;·&nbsp; </span>
        <span>BENGALURU &nbsp;·&nbsp; DELHI &nbsp;·&nbsp; MUMBAI &nbsp;·&nbsp; CHENNAI &nbsp;·&nbsp; HYDERABAD &nbsp;·&nbsp; KOLKATA &nbsp;·&nbsp; </span>
      </div>
    </div>
  </section>

  {/* Interactions Script */}
    </div>
  );
}
