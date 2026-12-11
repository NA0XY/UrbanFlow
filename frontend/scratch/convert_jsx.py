import re

raw_body_path = r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\scratch\raw_body.html'
jsx_dest = r'c:\Users\ADMIN\Desktop\Urban\UrbanFlow\frontend\src\LandingPage.jsx'

with open(raw_body_path, 'r', encoding='utf-8') as f:
    body = f.read()

# Replace class with className
body = re.sub(r'\bclass=', 'className=', body)

# Replace comments
body = re.sub(r'<!--(.*?)-->', r'{/*\1*/}', body)

# Replace style attribute with style object or react format
body = body.replace('style="animation-delay: -1.5s; animation-direction: reverse;"', 'style={{ animationDelay: "-1.5s", animationDirection: "reverse" }}')
body = body.replace('style="animation-delay: -0.5s;"', 'style={{ animationDelay: "-0.5s" }}')
body = body.replace('style="border-color: var(--color-amber);"', 'style={{ borderColor: "var(--color-amber)" }}')
body = body.replace('style="margin-bottom: 0.25rem;"', 'style={{ marginBottom: "0.25rem" }}')
body = body.replace('style="font-size: 0.6rem; opacity: 0.7;"', 'style={{ fontSize: "0.6rem", opacity: 0.7 }}')
body = body.replace('style="max-width: 600px; margin: 0 auto;"', 'style={{ maxWidth: "600px", margin: "0 auto" }}')

# Convert SVG specific attributes to camelCase
svg_attrs = {
    'stroke-width': 'strokeWidth',
    'stroke-dasharray': 'strokeDasharray',
    'stroke-dashoffset': 'strokeDashoffset',
    'stroke-linecap': 'strokeLinecap',
    'stroke-linejoin': 'strokeLinejoin',
    'fill-opacity': 'fillOpacity',
    'stroke-opacity': 'strokeOpacity',
    'text-anchor': 'textAnchor',
    'font-family': 'fontFamily',
    'font-size': 'fontSize',
    'font-weight': 'fontWeight',
    'letter-spacing': 'letterSpacing',
    'viewbox': 'viewBox',
    'aspect-ratio': 'aspectRatio',
    'cx': 'cx',
    'cy': 'cy',
    'r': 'r',
    'x1': 'x1',
    'y1': 'y1',
    'x2': 'x2',
    'y2': 'y2',
    'dx': 'dx',
    'dy': 'dy',
    'transform-origin': 'transformOrigin',
    'transform-box': 'transformBox',
}

for html_attr, jsx_attr in svg_attrs.items():
    body = re.sub(rf'\b{html_attr}=', f'{jsx_attr}=', body)

print("HTML converted to basic JSX format.")

# Now, let's build the full React file template
react_template = """import { useEffect, useRef, useState } from 'react';
import './LandingPage.css';

export default function LandingPage({ onExplore }) {
  const [rainVal, setRainVal] = useState(0.0);
  const [soilVal, setSoilVal] = useState(58);
  const [cnVal, setCnVal] = useState(74);

  const [selectedCity, setSelectedCity] = useState('Bengaluru');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [scrubberPosition, setScrubberPosition] = useState(30); // percentage
  const [mapCycleState, setMapCycleState] = useState(0);

  const [nodeOpacity, setNodeOpacity] = useState(1);
  const [particles, setParticles] = useState([]);
  const [isDragging, setIsDragging] = useState(false);

  const trackRef = useRef(null);
  const landingPageRef = useRef(null);

  // Initialize rain particles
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
    <div className="landing-page-wrapper" ref={landingPageRef}>
      {/* RENDER BODY */}
      ##BODY_CONTENT##
    </div>
  );
}
"""

# Let's replace elements in the body that require React bindings:
# 1. Rain particles container replacement
body = body.replace(
    '<div className="earth-horizon-box"></div>',
    '<div className="earth-horizon-box"></div>\n    {particles.map(p => (\n      <div key={p.id} className="rain-particle" style={{ left: p.left, animationDelay: p.delay, animationDuration: p.duration, opacity: p.opacity }} />\n    ))}'
)

# 2. Weather counter replacements
body = body.replace('<span className="live-rain-val">0.0</span>', '{rainVal}')
body = body.replace('<span className="live-soil-val">58</span>', '{soilVal}')
body = body.replace('<span className="live-cn-val">74</span>', '{cnVal}')

# 3. Scrubber replacements
body = body.replace(
    '<div className="timeline-progress-bar" id="timeline-progress"></div>',
    '<div className="timeline-progress-bar" id="timeline-progress" style={{ width: `${scrubberPosition}%` }}></div>'
)
body = body.replace(
    '<div className="timeline-scrubber-handle" id="timeline-handle"></div>',
    '<div className="timeline-scrubber-handle" id="timeline-handle" style={{ left: `${scrubberPosition}%` }} onMouseDown={handleMouseDown} onTouchStart={handleTouchStart}></div>'
)
body = body.replace(
    'className="timeline-scrubber-track"',
    'className="timeline-scrubber-track" ref={trackRef}'
)

# 4. City Select Dropdown triggers and options
body = body.replace(
    '<div className="city-select-box" id="city-dropdown-trigger">',
    '<div className="city-select-box" id="city-dropdown-trigger" onClick={(e) => { setDropdownOpen(!dropdownOpen); e.stopPropagation(); }}>'
)
body = body.replace(
    '<span id="current-city-name">Bengaluru</span>',
    '<span id="current-city-name">{selectedCity}</span>'
)
body = body.replace(
    '<div className="city-dropdown-menu" id="city-dropdown-menu">',
    '<div className={`city-dropdown-menu ${dropdownOpen ? "show" : ""}`} id="city-dropdown-menu" onMouseLeave={() => setDropdownOpen(false)}>'
)

# Replace city select items
for city in ['Bengaluru', 'Delhi', 'Mumbai', 'Chennai', 'Hyderabad', 'Kolkata']:
    target1 = f'<div className="city-dropdown-item active" data-city="{city}">{city}</div>'
    replacement1 = '<div className={`city-dropdown-item ${selectedCity === "' + city + '" ? "active" : ""}`} onClick={() => selectCity("' + city + '")}>' + city + '</div>'
    body = body.replace(target1, replacement1)

    target2 = f'<div className="city-dropdown-item" data-city="{city}">{city}</div>'
    replacement2 = '<div className={`city-dropdown-item ${selectedCity === "' + city + '" ? "active" : ""}`} onClick={() => selectCity("' + city + '")}>' + city + '</div>'
    body = body.replace(target2, replacement2)

# 5. Dashboard trigger callback hooks on CTA buttons / links
# In Manifesto links
body = body.replace(
    '<a href="#" className="manifesto-link">Explore the Dashboard →</a>',
    '<a href="#dashboard" className="manifesto-link" onClick={(e) => { e.preventDefault(); onExplore(); }}>Explore the Dashboard →</a>'
)

# 6. Map Showcase Nodes replacement
# We replace each static <circle> in row 1, 2, 3, 4 with a computed circle!
circles = re.findall(r'<circle cx="\d+" cy="\d+" r="5" className="map-node[^"]*"[^>]*/>', body)
print(f"Found {len(circles)} circles in raw body.")

for idx, circ in enumerate(circles):
    cx = re.search(r'cx="(\d+)"', circ).group(1)
    cy = re.search(r'cy="(\d+)"', circ).group(1)
    style = f' style={{{{ opacity: nodeOpacity }}}}' if idx not in [12, 15] else ''
    node_id = f' id="node-dyn-1"' if idx == 12 else (f' id="node-dyn-2"' if idx == 15 else '')
    replacement = '<circle cx="' + cx + '" cy="' + cy + '" r="5" className={`map-node ${getNodeClass(' + str(idx) + ')}`}' + node_id + style + ' />'
    body = body.replace(circ, replacement)

# Replace the template body placeholder
react_file = react_template.replace('##BODY_CONTENT##', body)

with open(jsx_dest, 'w', encoding='utf-8') as f_jsx:
    f_jsx.write(react_file)
print("React component saved to src/LandingPage.jsx")
