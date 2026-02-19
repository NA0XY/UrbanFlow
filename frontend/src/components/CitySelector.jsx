// UI dropdown to switch cities on the map
import React from 'react';

const cities = [
    "bengaluru",
    "mumbai",
    "chennai",
    "delhi",
    "hyderabad"
];

const CitySelector = ({ onSelect }) => {
    return (
        <select onChange={(e) => onSelect(e.target.value)}>
            {cities.map(city => (
                <option key={city} value={city}>{city}</option>
            ))}
        </select>
    );
};

export default CitySelector;
