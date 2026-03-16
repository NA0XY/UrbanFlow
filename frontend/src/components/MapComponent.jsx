import React, { useEffect, useState } from 'react';
import { MapContainer, TileLayer, GeoJSON, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import axios from 'axios';

const MapComponent = ({ city }) => {
  const [geoData, setGeoData] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const fetchData = async () => {
      setLoading(true);
      try {
        const response = await axios.get(`http://localhost:8000/api/predict/${city}`);
        setGeoData(response.data);
      } catch (error) {
        console.error("Error fetching map data:", error);
      }
      setLoading(false);
    };

    if (city) {
      fetchData();
    }
  }, [city]);

  const style = (feature) => {
    const prob = feature.properties.flood_prob || 0;
    return {
      fillColor: prob > 0.8 ? '#800026' :
                 prob > 0.6 ? '#BD0026' :
                 prob > 0.4 ? '#E31A1C' :
                 prob > 0.2 ? '#FC4E2A' :
                 '#FFEDA0',
      weight: 1,
      opacity: 1,
      color: 'white',
      dashArray: '3',
      fillOpacity: 0.7
    };
  };

  const onEachFeature = (feature, layer) => {
    if (feature.properties) {
      layer.bindPopup(`Hex ID: ${feature.properties.hex_id}<br/>Flood Probability: ${(feature.properties.flood_prob * 100).toFixed(2)}%`);
    }
  };

  const MapUpdater = ({ geoData }) => {
    const map = useMap();
    if (geoData && geoData.features && geoData.features.length > 0) {
      const coords = geoData.features[0].geometry.coordinates[0][0];
      // leaflet uses [lat, lng], geojson is [lng, lat]
      map.setView([coords[1], coords[0]], 11);
    }
    return null;
  };

  return (
    <div className="relative w-full h-[600px] border border-gray-300 rounded-lg overflow-hidden shadow-lg">
      {loading && (
        <div className="absolute inset-0 z-[1000] bg-white bg-opacity-70 flex items-center justify-center">
          <div className="text-xl font-semibold text-gray-700">Loading prediction map...</div>
        </div>
      )}
      <MapContainer center={[12.9716, 77.5946]} zoom={11} style={{ height: "100%", width: "100%" }}>
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        {geoData && (
          <>
            <MapUpdater geoData={geoData} />
            <GeoJSON data={geoData} style={style} onEachFeature={onEachFeature} />
          </>
        )}
      </MapContainer>
    </div>
  );
};

export default MapComponent;
