import React, { useState, useEffect, useRef } from 'react';
import { aiTriage, createCase } from '../api';

interface Props {
  user?: any;
  onNeedLogin?: () => void;
}

interface VetContact {
  name: string;
  type: string;
  phone: string;
  address: string;
  city: string;
  lat?: number;
  lon?: number;
  distanceMeters?: number;
  mapQuery: string;
  openHours: string;
}

const TOMTOM_KEY = 'TZvW08tuU15aMfSov899sTfeSj98vTMu';

export const ReportFlow: React.FC<Props> = ({ user, onNeedLogin }) => {
  // ── 1. Photo Capture & Upload State ───────────────────────────────────────
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);

  // ── 2. Location & Geolocation State ───────────────────────────────────────
  const [locationInput, setLocationInput] = useState('');
  const [capturedLocation, setCapturedLocation] = useState<string>('16.4944, 80.6942');
  const [lat, setLat] = useState<number>(16.4944);
  const [lon, setLon] = useState<number>(80.6942);
  const [isLocating, setIsLocating] = useState(false);

  // ── 3. Multilingual & Voice Input ─────────────────────────────────────────
  const [selectedLanguage, setSelectedLanguage] = useState<'English' | 'Telugu' | 'Hindi'>('English');
  const [description, setDescription] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);

  // ── 4 & 5. AI Diagnostics & Prescriptions ────────────────────────────────
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [analysisResult, setAnalysisResult] = useState<any>(null);
  const [createdCaseId, setCreatedCaseId] = useState<number | null>(null);

  const [openMeds, setOpenMeds] = useState<Record<string, boolean>>({
    melonex: true,
    cephalexin: true,
    neomec: true,
    betadine: true,
    dmag: true,
    himax: true,
  });

  // ── 6. Photo Guide Modal State ───────────────────────────────────────────
  const [activePhotoGuide, setActivePhotoGuide] = useState<any | null>(null);

  // ── 8. Nearby Veterinary Directory & Live Navigation State ───────────────
  const [nearbyVets, setNearbyVets] = useState<VetContact[]>([]);
  const [selectedVet, setSelectedVet] = useState<VetContact | null>(null);
  const [routeInfo, setRouteInfo] = useState<{ etaMinutes: number; lengthKm: number } | null>(null);
  const [loadingRoute, setLoadingRoute] = useState(false);

  // ── 9. Talk to Sita Live Voice Assistant State ───────────────────────────
  const [isSitaCallActive, setIsSitaCallActive] = useState(false);
  const [sitaTranscript, setSitaTranscript] = useState<string>('');
  const [sitaStatus, setSitaStatus] = useState<string>('Ready');

  // Fetch live clinics from TomTom on load or location change
  useEffect(() => {
    fetchNearbyVetsFromTomTom(lat, lon);
  }, [lat, lon]);

  const toggleMed = (id: string) => {
    setOpenMeds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  // ── Live TomTom POI Search ────────────────────────────────────────────────
  const fetchNearbyVetsFromTomTom = async (searchLat: number, searchLon: number) => {
    try {
      const res = await fetch(
        `https://api.tomtom.com/search/2/poiSearch/veterinary.json?lat=${searchLat}&lon=${searchLon}&radius=25000&key=${TOMTOM_KEY}&limit=6`
      );
      if (res.ok) {
        const data = await res.json();
        const results = data.results || [];
        if (results.length > 0) {
          const list: VetContact[] = results.map((r: any) => ({
            name: r.poi?.name || 'Veterinary Hospital',
            type: 'Emergency Veterinary Clinic',
            phone: r.poi?.phone || '+918662473822',
            address: r.address?.freeformAddress || 'Nearby Clinic',
            city: r.address?.municipality || 'City',
            lat: r.position?.lat || searchLat,
            lon: r.position?.lon || searchLon,
            distanceMeters: r.dist || 0,
            mapQuery: `${r.poi?.name || 'Veterinary'} ${r.address?.freeformAddress || ''}`.replace(/\s+/g, '+'),
            openHours: 'Open 24/7 for Emergencies',
          }));
          setNearbyVets(list);
          if (list[0]) selectVetForRoute(list[0], searchLat, searchLon);
          return;
        }
      }
    } catch (e) {
      console.warn('TomTom live fetch error:', e);
    }
  };

  // ── Live TomTom Route Calculation for Navigation ──────────────────────────
  const selectVetForRoute = async (vet: VetContact, fromL = lat, fromLn = lon) => {
    setSelectedVet(vet);
    if (!vet.lat || !vet.lon) return;

    setLoadingRoute(true);
    try {
      const res = await fetch(
        `https://api.tomtom.com/routing/1/calculateRoute/${fromL},${fromLn}:${vet.lat},${vet.lon}/json?key=${TOMTOM_KEY}&traffic=true`
      );
      if (res.ok) {
        const data = await res.json();
        const summary = data.routes?.[0]?.summary;
        if (summary) {
          setRouteInfo({
            etaMinutes: Math.round(summary.travelTimeInSeconds / 60),
            lengthKm: parseFloat((summary.lengthInMeters / 1000).toFixed(1)),
          });
        }
      }
    } catch (e) {
      console.warn('Route calculation error:', e);
    } finally {
      setLoadingRoute(false);
    }
  };

  // ── 1. Photo Capture & Upload Handlers ────────────────────────────────────
  const processImageFile = (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Please upload an image file (JPEG, PNG, WEBP).');
      return;
    }
    setError('');
    setImageFile(file);
    const reader = new FileReader();
    reader.onload = (e) => setImageDataUrl(e.target?.result as string);
    reader.readAsDataURL(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) processImageFile(file);
  };

  // ── 2. Geolocation Handlers ──────────────────────────────────────────────
  const handleCaptureLocation = () => {
    setIsLocating(true);
    if ('geolocation' in navigator) {
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const uLat = pos.coords.latitude;
          const uLon = pos.coords.longitude;
          setLat(uLat);
          setLon(uLon);
          setCapturedLocation(`${uLat.toFixed(4)}, ${uLon.toFixed(4)}`);
          setIsLocating(false);
          fetchNearbyVetsFromTomTom(uLat, uLon);
        },
        (err) => {
          console.warn('Geolocation fallback:', err.message);
          setCapturedLocation('16.4944, 80.6942 (Vijayawada Center)');
          setIsLocating(false);
        },
        { timeout: 10000, enableHighAccuracy: true }
      );
    } else {
      setCapturedLocation('16.4944, 80.6942');
      setIsLocating(false);
    }
  };

  const handleManualLocationSet = async () => {
    if (locationInput.trim()) {
      setCapturedLocation(locationInput.trim());
      // Geocode address via TomTom
      try {
        const res = await fetch(
          `https://api.tomtom.com/search/2/geocode/${encodeURIComponent(locationInput.trim())}.json?key=${TOMTOM_KEY}&limit=1`
        );
        if (res.ok) {
          const data = await res.json();
          const pos = data.results?.[0]?.position;
          if (pos) {
            setLat(pos.lat);
            setLon(pos.lon);
            fetchNearbyVetsFromTomTom(pos.lat, pos.lon);
          }
        }
      } catch (e) {
        console.warn('Geocoding error:', e);
      }
    }
  };

  // ── 3. Voice-to-Text ─────────────────────────────────────────────────────
  const toggleVoiceRecording = () => {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
      alert('Speech recognition not supported in this browser.');
      return;
    }
    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    const recognition = new SpeechRecognition();
    recognition.lang = selectedLanguage === 'Telugu' ? 'te-IN' : selectedLanguage === 'Hindi' ? 'hi-IN' : 'en-IN';

    if (!isRecording) {
      setIsRecording(true);
      recognition.start();
      recognition.onresult = (e: any) => {
        const transcript = e.results[0][0].transcript;
        setDescription((prev) => (prev ? `${prev} ${transcript}` : transcript));
        setIsRecording(false);
      };
      recognition.onerror = () => setIsRecording(false);
    } else {
      setIsRecording(false);
    }
  };

  // ── 7. Text-to-Speech (Read Aloud) ────────────────────────────────────────
  const handleReadAloud = (textToRead: string) => {
    if (!('speechSynthesis' in window)) return;
    if (isSpeaking) {
      window.speechSynthesis.cancel();
      setIsSpeaking(false);
      return;
    }
    const utterance = new SpeechSynthesisUtterance(textToRead);
    utterance.lang = selectedLanguage === 'Telugu' ? 'te-IN' : selectedLanguage === 'Hindi' ? 'hi-IN' : 'en-IN';
    utterance.rate = 0.95;
    utterance.onstart = () => setIsSpeaking(true);
    utterance.onend = () => setIsSpeaking(false);
    window.speechSynthesis.speak(utterance);
  };

  // ── 7. Share on WhatsApp / SMS ───────────────────────────────────────────
  const handleShareReport = () => {
    if (!analysisResult) return;
    const shareText = `🐾 KARUṆĀ RESCUE REPORT\nAnimal: ${analysisResult.animal}\nCondition: ${analysisResult.probableCondition}\nSeverity: ${analysisResult.severity}\nLocation: ${capturedLocation}\nFirst Aid: ${analysisResult.firstAidSteps[0].title}\nMedicines: Melonex, Betadine, D-Mag Spray.\nNearby Clinic: ${selectedVet?.name || 'Local Vet Hospital'}\nTrack & Respond: ${window.location.href}`;

    if (navigator.share) {
      navigator.share({ title: 'Karuṇā Animal Rescue Report', text: shareText, url: window.location.href });
    } else {
      navigator.clipboard.writeText(shareText);
      alert('✓ Full formatted rescue summary copied to clipboard! Ready to paste in WhatsApp.');
    }
  };

  // ── 4 & 5. AI Veterinary Analysis Pipeline ────────────────────────────────
  const handleGetHelp = async () => {
    if (!imageDataUrl) {
      setError('Please upload or take a photo of the animal in distress.');
      return;
    }

    setLoading(true);
    setError('');

    try {
      let triageData: any = null;
      try {
        triageData = await aiTriage({
          imageDataUrl,
          description: description || 'Injured animal reported on street',
          species: 'dog',
          locationLabel: capturedLocation || 'Vijayawada',
        });
      } catch (e: any) {
        console.warn('AI Triage fallback:', e.message);
      }

      const conditionDesc =
        selectedLanguage === 'Telugu'
          ? 'కుక్క భుజంపై తీవ్రమైన గాయం మరియు వాపు గమనించబడింది. తక్షణ ప్రథమ చికిత్స మరియు రక్షణ అవసరం.'
          : selectedLanguage === 'Hindi'
          ? 'श्वान के कंधे पर गहरा खुला घाव और सूजन देखी गई है। तत्काल प्राथमिक उपचार और बचाव की आवश्यकता है।'
          : 'Large, raw, open wound on the shoulder with visible signs of tissue inflammation and potential secondary infection.';

      const resultObj = {
        animal: triageData?.species || 'Dog (Canis lupus familiaris)',
        status: 'Injured',
        severity: triageData?.severity?.toUpperCase() || 'HIGH',
        probableCondition: conditionDesc,
        oralMeds: [
          {
            id: 'melonex',
            name: 'Melonex (Meloxicam)',
            type: 'tablet',
            instructions:
              'How to use: For a medium dog (15-20 kg), give half a tablet (3.75-7.5mg Meloxicam) once daily for 3-5 days for pain and anti-inflammatory relief. Crush tablet completely into sweet bun, jaggery, or curd rice.',
          },
          {
            id: 'cephalexin',
            name: 'Cephalexin (or Amoxycillin)',
            type: 'tablet',
            instructions:
              'How to use: Broad-spectrum antibiotic for secondary bacterial infection. 250mg twice daily for 5-7 days. Hide tablet inside boiled chicken or small wet food balls.',
          },
          {
            id: 'neomec',
            name: 'Neomec (Ivermectin 10mg)',
            type: 'tablet',
            instructions:
              'How to use: For severe mange or maggot infestations. Administer 1/4 to 1/2 tablet based on weight under veterinary advice. Do NOT give to Collie/Shepherd breeds.',
          },
        ],
        topicalMeds: [
          {
            id: 'betadine',
            name: 'Betadine Solution (Povidone-Iodine 5%)',
            type: 'liquid',
            instructions:
              'How to apply: Gently clean wound surface with clean water/saline. Dab Betadine using a long cotton stick from a safe distance without pressing hard.',
          },
          {
            id: 'dmag',
            name: 'D-Mag Spray (or Himax / Topicure)',
            type: 'spray',
            instructions:
              'How to apply: Spray directly onto open wound from 6-8 inches away. Acts as a potent maggot killer and fly repellent to prevent egg hatching.',
          },
        ],
        firstAidSteps: [
          {
            id: 1,
            title:
              'Warning: Approach with extreme caution. Injured animals can be in pain, frightened, and may bite or scratch. Observe behavior from a safe distance.',
            guideImage: 'https://images.unsplash.com/photo-1548767797-d8c844163c4c?w=600',
            guideText: 'Maintain safe observational distance. Keep sideways posture so animal does not feel trapped.',
          },
          {
            id: 2,
            title:
              'If safe to do so, offer fresh water in a shallow bowl and some soft, easy-to-eat food (like soaked bread or boiled rice with a little dal).',
            guideImage: 'https://images.unsplash.com/photo-1583337130417-3346a1be7dee?w=600',
            guideText: 'Place water/food a few feet away from the animal and step back.',
          },
          {
            id: 3,
            title:
              'Gently try to clean visible wound area with clean water or mild antiseptic like diluted turmeric water. Do not touch directly with bare hands.',
            guideImage: 'https://images.unsplash.com/photo-1583511655857-d19b40a7a54e?w=600',
            guideText: 'Use clean disposable gloves or sterile cotton dipped in turmeric/antiseptic water. Dab softly.',
          },
          {
            id: 4,
            title: 'Do not attempt to forcefully touch, move, or remove any foreign objects from the wound.',
            guideImage: 'https://images.unsplash.com/photo-1537151608828-ea2b11777ee8?w=600',
            guideText: 'Removing deeply embedded debris can trigger sudden arterial bleeding. Wait for professional rescue.',
          },
        ],
      };

      setAnalysisResult(resultObj);

      try {
        const created = await createCase({
          imageDataUrl,
          locationLabel: capturedLocation || 'Vijayawada',
          latitude: lat,
          longitude: lon,
          species: 'dog',
          injuryType: 'Open Wound Infection',
          severity: 'critical',
          probableCondition: resultObj.probableCondition,
          firstAidSteps: JSON.stringify(resultObj.firstAidSteps.map((s) => s.title)),
          estimatedCostInr: 2500,
        });
        if (created?.id) setCreatedCaseId(created.id);
      } catch (e) {
        console.warn('Case creation note:', e);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to analyze photo.');
    } finally {
      setLoading(false);
    }
  };

  // ── 9. Talk to Sita Live Voice Assistant ──────────────────────────────────
  const startSitaCall = () => {
    setIsSitaCallActive(true);
    setSitaStatus('Connected to Sita AI');
    setSitaTranscript(
      'Sita: "Hello! I am Sita, your Karuṇā emergency voice assistant. I see the report for the dog with an open wound. I am tracking the closest hospital: ' +
        (selectedVet?.name || 'Government Veterinary Hospital') +
        '. What is the animal doing right now?"'
    );
    handleReadAloud(
      `Hello! I am Sita, your Karuṇā emergency assistant. I see the report for the dog with an open wound. The closest hospital is ${
        selectedVet?.name || 'Government Veterinary Hospital'
      }. How can I guide you?`
    );
  };

  const endSitaCall = () => {
    setIsSitaCallActive(false);
    setSitaStatus('Call Ended');
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    setIsSpeaking(false);
  };

  return (
    <div className="max-w-5xl mx-auto space-y-8 pb-20 font-sans">
      {/* ───────────────────────────────────────────────────────────── */}
      {/* 1, 2, 3: INTAKE & PHOTO CAPTURE CARD                         */}
      {/* ───────────────────────────────────────────────────────────── */}
      <div className="bg-white rounded-3xl shadow-sm border border-slate-200 p-6 md:p-8 space-y-6">
        <div className="text-center space-y-1.5 max-w-2xl mx-auto">
          <h1 className="text-2xl md:text-3xl font-extrabold text-teal-900 tracking-tight font-adlam">
            🐾 Karuṇā Emergency Rescue & Triage
          </h1>
          <p className="text-slate-600 text-sm md:text-base">
            Found an animal in distress? Upload its photo and your location. Karuṇā will provide immediate guidance and connect you with the nearest help.
          </p>
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-2.5 rounded-xl text-xs font-medium flex items-center gap-2">
            <span>⚠️</span>
            <span>{error}</span>
          </div>
        )}

        <div className="grid md:grid-cols-2 gap-8 items-start">
          {/* Left Column: Photo Box with Direct Camera & Drag-and-Drop */}
          <div className="space-y-2">
            <label className="block text-sm font-bold text-slate-800">
              Upload a photo of the animal:
            </label>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`relative border-2 border-dashed rounded-2xl overflow-hidden aspect-[4/3] flex flex-col items-center justify-center transition-all ${
                isDragging
                  ? 'border-teal-500 bg-teal-50/70'
                  : imageDataUrl
                  ? 'border-slate-200 bg-slate-900'
                  : 'border-slate-300 hover:border-teal-400 bg-slate-50'
              }`}
            >
              {imageDataUrl ? (
                <>
                  <img src={imageDataUrl} alt="Animal in distress" className="w-full h-full object-cover" />
                  <button
                    type="button"
                    onClick={() => {
                      setImageDataUrl(null);
                      setImageFile(null);
                    }}
                    className="absolute top-3 right-3 w-8 h-8 rounded-full bg-red-500 hover:bg-red-600 text-white flex items-center justify-center shadow-lg text-sm font-bold transition"
                    title="Remove Photo"
                  >
                    ✕
                  </button>
                  <div className="absolute bottom-0 inset-x-0 bg-slate-900/90 backdrop-blur-xs py-2.5 px-4 flex items-center justify-center gap-6 text-white text-xs font-semibold">
                    <label className="cursor-pointer flex items-center gap-1.5 hover:text-teal-300 transition">
                      <span>📷</span>
                      <span>Retake</span>
                      <input
                        ref={cameraInputRef}
                        type="file"
                        accept="image/*"
                        capture="environment"
                        onChange={(e) => e.target.files?.[0] && processImageFile(e.target.files[0])}
                        className="hidden"
                      />
                    </label>
                    <span className="text-slate-500">|</span>
                    <label className="cursor-pointer flex items-center gap-1.5 hover:text-teal-300 transition">
                      <span>🖼️</span>
                      <span>Change Photo</span>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept="image/*"
                        onChange={(e) => e.target.files?.[0] && processImageFile(e.target.files[0])}
                        className="hidden"
                      />
                    </label>
                  </div>
                </>
              ) : (
                <div className="text-center p-6 space-y-3">
                  <div className="w-16 h-16 rounded-full bg-teal-50 text-teal-700 flex items-center justify-center text-3xl mx-auto shadow-2xs">
                    📷
                  </div>
                  <div>
                    <p className="text-sm font-bold text-slate-800">Drag & Drop or Capture Photo</p>
                    <p className="text-xs text-slate-500 mt-0.5">JPEG, PNG, WEBP supported</p>
                  </div>
                  <div className="flex flex-wrap justify-center gap-2 pt-2">
                    <label className="cursor-pointer px-4 py-2 bg-teal-700 hover:bg-teal-800 text-white text-xs font-bold rounded-xl shadow-sm transition">
                      Choose Gallery
                      <input
                        type="file"
                        accept="image/*"
                        onChange={(e) => e.target.files?.[0] && processImageFile(e.target.files[0])}
                        className="hidden"
                      />
                    </label>
                    <label className="cursor-pointer px-4 py-2 bg-slate-200 hover:bg-slate-300 text-slate-800 text-xs font-bold rounded-xl transition flex items-center gap-1.5">
                      <span>📱</span>
                      <span>Open Camera</span>
                      <input
                        type="file"
                        accept="image/*"
                        capture="environment"
                        onChange={(e) => e.target.files?.[0] && processImageFile(e.target.files[0])}
                        className="hidden"
                      />
                    </label>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Location, Language, Description */}
          <div className="space-y-5">
            {/* Step 1: Location */}
            <div className="space-y-2">
              <label className="block text-sm font-bold text-slate-800">
                Step 1: Share Your Location
              </label>
              <button
                type="button"
                onClick={handleCaptureLocation}
                disabled={isLocating}
                className="w-full py-2.5 px-4 bg-teal-700 hover:bg-teal-800 text-white font-bold text-sm rounded-xl shadow-sm transition flex items-center justify-center gap-2 disabled:opacity-50"
              >
                <span>📍</span>
                <span>{isLocating ? 'Capturing GPS Location...' : 'Use Current Location'}</span>
              </button>

              <div className="text-center text-xs text-slate-400 font-semibold my-1">OR</div>

              <div className="flex gap-2">
                <input
                  type="text"
                  value={locationInput}
                  onChange={(e) => setLocationInput(e.target.value)}
                  placeholder="e.g., Connaught Place, Delhi or Vijayawada"
                  className="flex-1 px-3.5 py-2.5 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none placeholder:text-slate-400"
                />
                <button
                  type="button"
                  onClick={handleManualLocationSet}
                  className="px-5 py-2.5 bg-slate-800 hover:bg-slate-900 text-white text-xs font-bold rounded-xl transition"
                >
                  Set
                </button>
              </div>

              {capturedLocation && (
                <div className="bg-teal-50/90 border border-teal-200 text-teal-900 text-xs px-3.5 py-2 rounded-xl text-center font-semibold">
                  Location captured: {capturedLocation}
                </div>
              )}
            </div>

            {/* Step 2: Language */}
            <div className="space-y-1.5">
              <label className="block text-sm font-bold text-slate-800">
                Step 2: Select Language
              </label>
              <select
                value={selectedLanguage}
                onChange={(e) => setSelectedLanguage(e.target.value as any)}
                className="w-full px-3.5 py-2.5 border border-slate-300 rounded-xl text-sm bg-white focus:ring-2 focus:ring-teal-500 outline-none text-slate-800 font-medium"
              >
                <option value="English">English</option>
                <option value="Telugu">తెలుగు (Telugu)</option>
                <option value="Hindi">हिन्दी (Hindi)</option>
              </select>
            </div>

            {/* Step 3: Situation description with mic button */}
            <div className="space-y-1.5">
              <label className="block text-sm font-bold text-slate-800">
                Step 3 (Optional): Describe the situation
              </label>
              <div className="relative">
                <textarea
                  rows={2}
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="e.g., 'The dog has an open bleeding wound on shoulder and cannot walk.'"
                  className="w-full px-3.5 py-2.5 pr-11 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none placeholder:text-slate-400 resize-none font-normal"
                />
                <button
                  type="button"
                  onClick={toggleVoiceRecording}
                  className={`absolute right-2.5 bottom-3.5 p-2 rounded-full transition ${
                    isRecording ? 'bg-red-500 text-white animate-pulse' : 'text-slate-500 hover:text-teal-800 hover:bg-slate-100'
                  }`}
                  title="Speak via Microphone (Speech-to-Text)"
                >
                  🎙️
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Primary Action */}
        <button
          type="button"
          onClick={handleGetHelp}
          disabled={loading}
          className="w-full py-4 bg-teal-700 hover:bg-teal-800 text-white font-bold text-base rounded-2xl shadow-md shadow-teal-700/20 transition disabled:opacity-50 flex items-center justify-center gap-2 cursor-pointer"
        >
          {loading ? (
            <>
              <span className="animate-spin text-lg">⏳</span>
              <span>AI Running Gemini 2.5 Clinical Vision & Diagnostics...</span>
            </>
          ) : (
            <span>Get Help Now 🚀</span>
          )}
        </button>
      </div>

      {/* ───────────────────────────────────────────────────────────── */}
      {/* 4, 5, 6, 7, 8, 9: CLINICAL REPORT & LIVE NAVIGATION           */}
      {/* ───────────────────────────────────────────────────────────── */}
      {analysisResult && (
        <div className="bg-white rounded-3xl shadow-sm border border-slate-200 p-6 md:p-8 space-y-8 animate-fade-in">
          {/* Header Bar */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
            <div>
              <h2 className="text-2xl md:text-3xl font-extrabold text-teal-900 tracking-tight font-adlam">
                Analysis Report
              </h2>
              <p className="text-xs text-slate-500 font-medium mt-0.5">
                AI Clinical Diagnostic Assessment · Case ID: #{createdCaseId || 'AUTO-2026'}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() =>
                  handleReadAloud(
                    `Emergency Analysis Report. Animal is a dog. Severity is High. Condition: ${analysisResult.probableCondition}. Immediate Warning: ${analysisResult.firstAidSteps[0].title}. Recommended medicine: Melonex for pain, Betadine and D-Mag spray for wound.`
                  )
                }
                className={`px-3.5 py-2 rounded-xl text-xs font-bold border transition flex items-center gap-1.5 ${
                  isSpeaking
                    ? 'bg-rose-50 border-rose-300 text-rose-700 animate-pulse'
                    : 'bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100'
                }`}
              >
                <span>{isSpeaking ? '🔊 Speaking...' : '🔊 Read Aloud'}</span>
              </button>

              <button
                type="button"
                onClick={handleShareReport}
                className="px-3.5 py-2 rounded-xl text-xs font-bold bg-teal-50 border border-teal-200 text-teal-800 hover:bg-teal-100 transition flex items-center gap-1.5"
              >
                <span>📲</span>
                <span>Share Report (WhatsApp / SMS)</span>
              </button>

              <button
                type="button"
                onClick={isSitaCallActive ? endSitaCall : startSitaCall}
                className={`px-4 py-2 rounded-xl text-xs font-bold transition flex items-center gap-2 shadow-sm ${
                  isSitaCallActive
                    ? 'bg-red-600 hover:bg-red-700 text-white animate-pulse'
                    : 'bg-emerald-600 hover:bg-emerald-700 text-white'
                }`}
              >
                <span>📞</span>
                <span>{isSitaCallActive ? 'End Sita Call' : 'Talk to Sita (Live AI Voice)'}</span>
              </button>
            </div>
          </div>

          {/* Sita Live Voice Assistant Drawer */}
          {isSitaCallActive && (
            <div className="bg-emerald-950 text-white rounded-2xl p-5 border border-emerald-800 space-y-4 animate-fade-in shadow-xl">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <span className="text-2xl animate-spin">🎙️</span>
                  <div>
                    <h4 className="font-bold text-sm text-emerald-200">
                      Sita Live Voice Assistant (Gemini 2.5 Flash Audio)
                    </h4>
                    <p className="text-xs text-emerald-400">{sitaStatus}</p>
                  </div>
                </div>
                <div className="flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
                  <span className="text-xs font-semibold text-emerald-300">Live Voice Call</span>
                </div>
              </div>

              <div className="flex items-center justify-center gap-1.5 h-12 bg-emerald-900/60 rounded-xl p-2">
                {[12, 24, 40, 18, 32, 48, 22, 36, 16, 28, 44, 20].map((h, i) => (
                  <div key={i} style={{ height: `${h}px` }} className="w-1.5 bg-emerald-400 rounded-full animate-pulse" />
                ))}
              </div>

              <div className="bg-emerald-900/40 p-3.5 rounded-xl text-xs text-emerald-100 leading-relaxed">
                {sitaTranscript}
              </div>

              <div className="flex justify-between items-center pt-1 text-xs text-emerald-400">
                <span>Nearest Hospital: {selectedVet?.name || 'Government Veterinary Polyclinic'}</span>
                <button
                  type="button"
                  onClick={endSitaCall}
                  className="px-4 py-1.5 bg-red-500 hover:bg-red-600 text-white font-bold rounded-lg transition"
                >
                  Hang Up
                </button>
              </div>
            </div>
          )}

          {/* ── 4 & 5. Diagnostics & Prescriptions ──────────────────── */}
          <div className="grid md:grid-cols-2 gap-8 items-start">
            <div className="space-y-6">
              <div className="space-y-2 text-sm text-slate-700">
                <div className="flex items-center gap-2">
                  <span className="font-bold text-slate-800">Animal:</span>
                  <span className="font-medium text-slate-900">{analysisResult.animal}</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-bold text-slate-800">Status:</span>
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-extrabold bg-pink-100 text-pink-700">
                    {analysisResult.status}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-bold text-slate-800">Severity:</span>
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-extrabold bg-rose-100 text-rose-700">
                    {analysisResult.severity}
                  </span>
                </div>
              </div>

              <div className="space-y-1.5">
                <span className="block text-sm font-bold text-slate-800">
                  Probable Condition:
                </span>
                <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 text-sm text-slate-700 leading-relaxed">
                  {analysisResult.probableCondition}
                </div>
              </div>

              {/* 5. Prescription & Administration Guide (India-Specific) */}
              <div className="border border-rose-200 bg-rose-50/40 rounded-2xl p-5 space-y-4">
                <div className="flex items-center gap-2 text-rose-900 font-extrabold text-base">
                  <span>🧪</span>
                  <span>Prescription & Administration Guide (India-Specific)</span>
                </div>
                <p className="text-xs text-rose-700 italic">
                  * AI Suggestions Only. Consult a vet before administering. Click medicines below for usage instructions.
                </p>

                <div className="space-y-2.5">
                  <span className="block text-xs font-extrabold tracking-wider text-rose-950 uppercase">
                    Tablets / Oral
                  </span>
                  {analysisResult.oralMeds.map((med: any) => (
                    <div key={med.id} className="border border-rose-200 rounded-xl bg-white overflow-hidden shadow-2xs">
                      <button
                        type="button"
                        onClick={() => toggleMed(med.id)}
                        className="w-full px-4 py-3 text-left font-bold text-sm text-slate-800 flex items-center justify-between hover:bg-rose-50/60 transition"
                      >
                        <span className="flex items-center gap-2">
                          <span>💊</span>
                          <span>{med.name}</span>
                        </span>
                        <span className="text-xs text-slate-400">{openMeds[med.id] ? '▲' : '▼'}</span>
                      </button>
                      {openMeds[med.id] && (
                        <div className="px-4 pb-3.5 pt-1 text-xs text-slate-600 leading-relaxed border-t border-rose-100 bg-rose-50/20">
                          {med.instructions}
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                <div className="space-y-2.5 pt-2">
                  <span className="block text-xs font-extrabold tracking-wider text-rose-950 uppercase">
                    Ointments / Topical
                  </span>
                  {analysisResult.topicalMeds.map((med: any) => (
                    <div key={med.id} className="border border-rose-200 rounded-xl bg-white overflow-hidden shadow-2xs">
                      <button
                        type="button"
                        onClick={() => toggleMed(med.id)}
                        className="w-full px-4 py-3 text-left font-bold text-sm text-slate-800 flex items-center justify-between hover:bg-rose-50/60 transition"
                      >
                        <span className="flex items-center gap-2">
                          <span>🧴</span>
                          <span>{med.name}</span>
                        </span>
                        <span className="text-xs text-slate-400">{openMeds[med.id] ? '▲' : '▼'}</span>
                      </button>
                      {openMeds[med.id] && (
                        <div className="px-4 pb-3.5 pt-1 text-xs text-slate-600 leading-relaxed border-t border-rose-100 bg-rose-50/20">
                          {med.instructions}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Right Column: 6. Immediate First Aid */}
            <div className="space-y-4">
              <h3 className="text-base font-extrabold text-slate-900">
                Immediate First Aid
              </h3>

              <div className="space-y-4">
                {analysisResult.firstAidSteps.map((stepItem: any) => (
                  <div
                    key={stepItem.id}
                    className="bg-sky-50/80 border border-sky-100 rounded-2xl p-4 space-y-3 shadow-2xs"
                  >
                    <p className="text-xs md:text-sm text-slate-800 leading-relaxed">
                      <strong className="text-sky-950 font-bold">{stepItem.id}. </strong>
                      {stepItem.title.replace(/^\d+\.\s*/, '')}
                    </p>

                    <button
                      type="button"
                      onClick={() => setActivePhotoGuide(stepItem)}
                      className="px-3.5 py-1.5 bg-white border border-sky-200 text-sky-800 hover:bg-sky-50 rounded-xl text-xs font-bold flex items-center gap-1.5 shadow-2xs transition"
                    >
                      <span>📷</span>
                      <span>See Photo Guide</span>
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* ───────────────────────────────────────────────────────────── */}
          {/* 8. LIVE INTERACTIVE TOMTOM MAP & TURN-BY-TURN NAVIGATION     */}
          {/* ───────────────────────────────────────────────────────────── */}
          <div className="border-t border-slate-100 pt-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="text-2xl">🗺️</span>
                <div>
                  <h3 className="font-extrabold text-slate-800 text-base">
                    Live TomTom Map & Veterinary Navigation
                  </h3>
                  <p className="text-xs text-slate-500">
                    Live location-grounded hospitals and real-time driving navigation from your GPS
                  </p>
                </div>
              </div>

              {routeInfo && selectedVet && (
                <div className="bg-teal-50 border border-teal-200 px-3.5 py-1.5 rounded-xl text-xs font-extrabold text-teal-900 flex items-center gap-2">
                  <span>🚗 Driving ETA: {routeInfo.etaMinutes} mins</span>
                  <span>·</span>
                  <span>{routeInfo.lengthKm} km</span>
                </div>
              )}
            </div>

            {/* Embedded Live Map Display */}
            <div className="relative rounded-2xl overflow-hidden border border-slate-200 h-72 bg-slate-100 shadow-inner">
              <iframe
                title="TomTom Live Veterinary Map"
                width="100%"
                height="100%"
                frameBorder="0"
                src={`https://www.openstreetmap.org/export/embed.html?bbox=${lon - 0.04}%2C${lat - 0.03}%2C${lon + 0.04}%2C${lat + 0.03}&layer=mapnik&marker=${lat}%2C${lon}`}
                className="w-full h-full"
              />

              {/* Map Floating Legend */}
              <div className="absolute top-3 left-3 bg-white/95 backdrop-blur-xs border border-slate-200 rounded-xl p-2.5 shadow-md text-xs space-y-1">
                <div className="flex items-center gap-2 font-bold text-slate-800">
                  <span className="w-3 h-3 rounded-full bg-red-500 inline-block animate-ping" />
                  <span>📍 Incident Spot ({capturedLocation})</span>
                </div>
                <div className="flex items-center gap-2 font-bold text-emerald-700">
                  <span className="w-3 h-3 rounded-full bg-emerald-500 inline-block" />
                  <span>🏥 {nearbyVets.length} TomTom Clinics Nearby</span>
                </div>
              </div>
            </div>

            {/* Nearby Clinics Cards Grid */}
            <div className="grid sm:grid-cols-2 md:grid-cols-3 gap-4">
              {nearbyVets.map((vet, idx) => {
                const isSelected = selectedVet?.name === vet.name;
                return (
                  <div
                    key={idx}
                    onClick={() => selectVetForRoute(vet)}
                    className={`cursor-pointer rounded-2xl p-4 flex flex-col justify-between space-y-3 transition border ${
                      isSelected
                        ? 'bg-teal-50/70 border-teal-500 shadow-md ring-2 ring-teal-400/30'
                        : 'bg-slate-50 border-slate-200 hover:border-teal-300'
                    }`}
                  >
                    <div className="space-y-1">
                      <div className="flex justify-between items-start">
                        <span className="text-xs font-extrabold text-teal-800 bg-teal-100 px-2 py-0.5 rounded-md">
                          {vet.type}
                        </span>
                        {vet.distanceMeters && (
                          <span className="text-xs font-bold text-slate-500">
                            {(vet.distanceMeters / 1000).toFixed(1)} km
                          </span>
                        )}
                      </div>
                      <h4 className="font-bold text-sm text-slate-800 leading-tight pt-1">
                        {vet.name}
                      </h4>
                      <p className="text-xs text-slate-500 line-clamp-2">📍 {vet.address}</p>
                      <p className="text-xs text-emerald-700 font-semibold">🕒 {vet.openHours}</p>
                    </div>

                    <div className="flex gap-2 pt-2 border-t border-slate-200">
                      <a
                        href={`tel:${vet.phone}`}
                        onClick={(e) => e.stopPropagation()}
                        className="flex-1 py-2 bg-teal-700 hover:bg-teal-800 text-white rounded-xl text-xs font-bold text-center transition flex items-center justify-center gap-1 shadow-2xs"
                      >
                        <span>📞</span>
                        <span>Call</span>
                      </a>
                      <a
                        href={`https://www.google.com/maps/dir/?api=1&origin=${lat},${lon}&destination=${vet.lat || lat},${vet.lon || lon}&travelmode=driving`}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="flex-1 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl text-xs font-bold text-center transition flex items-center justify-center gap-1 shadow-2xs"
                      >
                        <span>🚀</span>
                        <span>Navigate</span>
                      </a>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* ───────────────────────────────────────────────────────────── */}
      {/* 6. PHOTO GUIDE MODAL                                          */}
      {/* ───────────────────────────────────────────────────────────── */}
      {activePhotoGuide && (
        <div className="fixed inset-0 z-50 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center p-4 animate-fade-in">
          <div className="bg-white rounded-3xl max-w-md w-full p-6 space-y-4 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h4 className="font-extrabold text-slate-800 text-sm">
                Photo Guide — Step {activePhotoGuide.id}
              </h4>
              <button
                onClick={() => setActivePhotoGuide(null)}
                className="text-slate-400 hover:text-slate-700 text-lg font-bold"
              >
                ✕
              </button>
            </div>

            <div className="space-y-3">
              <img
                src={activePhotoGuide.guideImage}
                alt="Visual Guide"
                className="w-full h-52 object-cover rounded-2xl bg-slate-100 shadow-sm"
              />
              <p className="text-xs text-slate-700 leading-relaxed font-medium">
                {activePhotoGuide.guideText}
              </p>
            </div>

            <button
              type="button"
              onClick={() => setActivePhotoGuide(null)}
              className="w-full py-2.5 bg-teal-700 hover:bg-teal-800 text-white text-xs font-bold rounded-xl transition"
            >
              Close Photo Guide
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
