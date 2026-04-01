import { useState } from 'react'
import MapComponent from './components/MapComponent'
import './App.css'

function App() {
  const [city, setCity] = useState('bengaluru');

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col items-center">
      <header className="w-full bg-blue-900 text-white p-4 shadow-md flex justify-between items-center">
        <h1 className="text-2xl font-bold">UrbanFlow: Flood Risk Dashboard</h1>
        <select 
          value={city} 
          onChange={(e) => setCity(e.target.value)}
          className="bg-blue-800 text-white border border-blue-700 rounded p-2"
        >
          <option value="bengaluru">Bengaluru</option>
          <option value="chennai">Chennai</option>
          <option value="mumbai">Mumbai</option>
          <option value="delhi">Delhi</option>
          <option value="hyderabad">Hyderabad</option>
        </select>
      </header>
      
      <main className="flex-1 w-full max-w-7xl p-6">
        <div className="bg-white p-6 rounded-lg shadow-lg">
          <h2 className="text-xl font-semibold mb-4 text-gray-800">
            Real-time Flood Probability Map - {city.charAt(0).toUpperCase() + city.slice(1)}
          </h2>
          <MapComponent city={city} />
        </div>
      </main>
    </div>
  )
}

export default App
