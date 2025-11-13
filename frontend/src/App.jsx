import {useEffect, useState} from "react";
import RadarChart from "./components/Graph/RadarChart.jsx";

function App() {
    const [data, setData] = useState({
        EXT: 0.9,
        NEU: 0.1,
        AGR: 0.8,
        CON: 0.7,
        OPN: 0.9,
        name: 'Rodrigo',
        text: 'This person is energetic, social, and radiates positivity. Their low neuroticism keeps them emotionally stable, while high agreeableness makes them warm and kind. With strong conscientiousness, they stay motivated and reliable, and their openness fuels curiosity and excitement for new experiences. They likely lead a fulfilling, joyful life, inspiring those around them.'

    });

    useEffect(() => {
        const updateValues = () => {
            setData(prevData => {
                const randomDelta = () => (Math.random() - 0.5) * 0.05; // Small random changes

                const newData = {
                    ...prevData,
                    EXT: Math.min(1, Math.max(0, prevData.EXT + randomDelta())),
                    NEU: Math.min(1, Math.max(0, prevData.NEU + randomDelta())),
                    AGR: Math.min(1, Math.max(0, prevData.AGR + randomDelta())),
                    CON: Math.min(1, Math.max(0, prevData.CON + randomDelta())),
                    OPN: Math.min(1, Math.max(0, prevData.OPN + randomDelta())),
                };

                return newData;
            });
        };

        const significantChange = () => {
            setData(prevData => ({
                ...prevData,
                EXT: Math.random(),
                NEU: Math.random(),
                AGR: Math.random(),
                CON: Math.random(),
                OPN: Math.random()
            }));
        };

        const interval = setInterval(updateValues, 1000);
        const significantInterval = setInterval(significantChange, 20000);

        return () => {
            clearInterval(interval);
            clearInterval(significantInterval);
        };
    }, []);

    return (
        <div className="flex flex-col items-center justify-center min-h-screen bg-gray-900 text-white p-6">
            <div className="bg-gray-800 p-6 rounded-2xl shadow-lg max-w-lg w-full text-center">
                <h2 className="text-2xl font-semibold"><span className="text-green-400">{data.name}</span>&apos;s Emotional State</h2>
                <p className="text-gray-300 mt-4">{data.text}</p>
                <div className="mt-6">
                    <RadarChart data={data}/>
                </div>
            </div>
        </div>
    );
}

export default App;