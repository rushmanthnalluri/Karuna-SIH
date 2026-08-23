import React, { useEffect, useState } from 'react';
import { getOpenCases, donate, subscribeToCaseUpdates } from '../api';

interface DonationFormState {
  donorName: string;
  amountInr: string;
  message: string;
}

const EMPTY_FORM: DonationFormState = {
  donorName: '',
  amountInr: '500',
  message: '',
};

const getSpeciesEmoji = (species?: string) => {
  const s = (species || '').toLowerCase();
  if (s.includes('dog') || s.includes('pup')) return '🐕';
  if (s.includes('cat') || s.includes('kitten')) return '🐈';
  if (s.includes('cow') || s.includes('calf') || s.includes('cattle')) return '🐄';
  if (s.includes('bird') || s.includes('pigeon') || s.includes('parrot')) return '🐦';
  return '🐾';
};

export const DonatePage: React.FC = () => {
  const [cases, setCases] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [donating, setDonating] = useState<number | null>(null);
  const [selectedCaseId, setSelectedCaseId] = useState<number | null>(null);
  const [form, setForm] = useState<DonationFormState>(EMPTY_FORM);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [showConfetti, setShowConfetti] = useState(false);

  const loadCases = (showLoading = false) => {
    if (showLoading) setLoading(true);
    getOpenCases()
      .then((data) => setCases(Array.isArray(data) ? data : []))
      .catch(() => setCases([]))
      .finally(() => {
        if (showLoading) setLoading(false);
      });
  };

  useEffect(() => {
    loadCases(true);
    return subscribeToCaseUpdates(() => loadCases(false));
  }, []);

  const startDonation = (caseId: number) => {
    setSelectedCaseId(caseId);
    setForm({ ...EMPTY_FORM });
    setNotice('');
    setError('');
  };

  const handleDonate = async (caseId: number) => {
    const donorName = form.donorName.trim();
    const amountInr = Number(form.amountInr);
    if (!donorName) {
      setError('Please enter your name.');
      return;
    }
    if (!Number.isFinite(amountInr) || amountInr < 10) {
      setError('Minimum donation is ₹10.');
      return;
    }
    setDonating(caseId);
    setError('');
    setNotice('');
    try {
      await donate(caseId, {
        donorName,
        amountInr: Math.round(amountInr),
        message: form.message.trim() || undefined,
      });
      loadCases(false);
      setNotice(`Thank you, ${donorName}! Your contribution of ₹${amountInr} directly funds this animal's recovery.`);
      setSelectedCaseId(null);
      setForm(EMPTY_FORM);
      setShowConfetti(true);
      setTimeout(() => setShowConfetti(false), 5000);
    } catch (err: any) {
      setError(err.message || 'Donation processing failed.');
    } finally {
      setDonating(null);
    }
  };

  if (loading) {
    return (
      <div className="max-w-4xl mx-auto space-y-4">
        <div className="h-8 w-48 bg-slate-200 rounded-lg animate-pulse" />
        <div className="grid md:grid-cols-2 gap-4">
          {[1, 2].map((n) => (
            <div key={n} className="bg-white rounded-2xl p-5 border border-slate-200 h-64 animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Header Banner */}
      <div className="bg-gradient-to-r from-teal-700 to-emerald-700 rounded-2xl p-6 text-white shadow-md">
        <div className="flex items-center gap-3">
          <span className="text-3xl">💚</span>
          <div>
            <h1 className="text-2xl font-bold font-adlam">Support Medical Care</h1>
            <p className="text-teal-100 text-sm mt-0.5">
              100% of your contributions go directly toward medication, surgeries, and shelter for street animals.
            </p>
          </div>
        </div>
      </div>

      {showConfetti && (
        <div className="bg-emerald-50 border border-emerald-300 rounded-2xl p-4 text-center text-emerald-800 font-bold animate-bounce shadow-md">
          🎉 🎊 Thank you for your kindness! A life is being saved. 🐕 🐱
        </div>
      )}

      {notice && (
        <div className="text-sm text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-xl p-4 flex items-center gap-2">
          <span>✓</span>
          <span>{notice}</span>
        </div>
      )}

      {error && (
        <div className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-xl p-4 flex items-center gap-2">
          <span>⚠️</span>
          <span>{error}</span>
        </div>
      )}

      {cases.length === 0 ? (
        <div className="bg-white rounded-2xl p-12 text-center border border-slate-200 shadow-sm">
          <div className="text-4xl mb-2">🎉</div>
          <h3 className="text-lg font-bold text-slate-800">All current rescue cases are fully funded!</h3>
          <p className="text-sm text-slate-500 mt-1">Check back soon or report an animal that needs emergency support.</p>
        </div>
      ) : (
        <div className="grid md:grid-cols-2 gap-6">
          {cases.map((c) => {
            const raised = c.donations?.reduce((s: number, d: any) => s + (d.amountInr || d.amount || 0), 0) || c.donatedAmountInr || 0;
            const goal = c.estimatedCostInr || 2000;
            const pct = goal > 0 ? Math.min(100, Math.round((raised / goal) * 100)) : 0;
            const remaining = Math.max(0, goal - raised);

            // SVG Circular Ring math
            const radius = 32;
            const circumference = 2 * Math.PI * radius;
            const strokeDashoffset = circumference - (pct / 100) * circumference;

            return (
              <div
                key={c.id}
                className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm hover:shadow-md transition flex flex-col justify-between"
              >
                <div>
                  <div className="relative mb-3">
                    {c.imageDataUrl ? (
                      <img src={c.imageDataUrl} alt="" className="w-full h-44 object-cover rounded-xl bg-slate-100" />
                    ) : (
                      <div className="w-full h-44 bg-teal-50/70 rounded-xl flex items-center justify-center text-6xl">
                        {getSpeciesEmoji(c.species)}
                      </div>
                    )}
                    <span
                      className={`absolute top-2.5 right-2.5 text-xs font-bold px-2.5 py-1 rounded-full uppercase shadow-sm ${
                        c.severity === 'critical'
                          ? 'bg-red-500 text-white'
                          : c.severity === 'urgent'
                          ? 'bg-orange-500 text-white'
                          : 'bg-emerald-500 text-white'
                      }`}
                    >
                      {c.severity || 'urgent'}
                    </span>
                  </div>

                  <div className="flex items-start justify-between gap-2 mb-2">
                    <div>
                      <span className="text-xs font-bold text-slate-400 uppercase">Case #{c.id} · {c.species || 'Animal'}</span>
                      <h3 className="font-bold text-slate-800 text-base leading-tight">
                        {c.probableCondition || 'Emergency rescue & care'}
                      </h3>
                    </div>
                  </div>

                  <p className="text-xs text-slate-500 mb-4 flex items-center gap-1">
                    <span>📍</span>
                    <span>{c.locationLabel || 'Location available on dispatch'}</span>
                  </p>

                  {/* Circular Progress & Numbers Row */}
                  <div className="flex items-center gap-4 bg-slate-50 p-3.5 rounded-xl border border-slate-100">
                    <div className="relative w-16 h-16 shrink-0 flex items-center justify-center">
                      <svg className="w-16 h-16 -rotate-90 transform" viewBox="0 0 80 80">
                        <circle
                          cx="40"
                          cy="40"
                          r={radius}
                          stroke="#e2e8f0"
                          strokeWidth="7"
                          fill="transparent"
                        />
                        <circle
                          cx="40"
                          cy="40"
                          r={radius}
                          stroke="#0d9488"
                          strokeWidth="7"
                          strokeDasharray={circumference}
                          strokeDashoffset={strokeDashoffset}
                          strokeLinecap="round"
                          fill="transparent"
                          className="transition-all duration-700 ease-out"
                        />
                      </svg>
                      <span className="absolute text-xs font-bold text-slate-800">{pct}%</span>
                    </div>

                    <div className="flex-1 min-w-0 text-sm">
                      <div className="flex justify-between">
                        <span className="text-slate-500 text-xs">Raised:</span>
                        <span className="font-bold text-teal-700">₹{raised.toLocaleString('en-IN')}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500 text-xs">Goal:</span>
                        <span className="font-semibold text-slate-700">₹{goal.toLocaleString('en-IN')}</span>
                      </div>
                      <div className="flex justify-between border-t border-slate-200 mt-1 pt-0.5">
                        <span className="text-slate-500 text-xs">Needed:</span>
                        <span className="font-bold text-amber-700 text-xs">₹{remaining.toLocaleString('en-IN')}</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Donation Form or Donate Button */}
                {selectedCaseId === c.id ? (
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      handleDonate(c.id);
                    }}
                    className="mt-4 border-t border-slate-100 pt-4 space-y-3"
                  >
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">Your Name</label>
                      <input
                        value={form.donorName}
                        onChange={(e) => setForm({ ...form, donorName: e.target.value })}
                        className="w-full p-2.5 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none"
                        placeholder="e.g. Priya Sharma"
                        required
                      />
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">Select Amount (INR)</label>
                      <div className="grid grid-cols-4 gap-2 mb-2">
                        {['100', '250', '500', '1000'].map((amt) => (
                          <button
                            type="button"
                            key={amt}
                            onClick={() => setForm({ ...form, amountInr: amt })}
                            className={`py-1.5 rounded-lg text-xs font-bold border transition ${
                              form.amountInr === amt
                                ? 'bg-teal-600 text-white border-teal-600'
                                : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                            }`}
                          >
                            ₹{amt}
                          </button>
                        ))}
                      </div>
                      <input
                        type="number"
                        min="10"
                        value={form.amountInr}
                        onChange={(e) => setForm({ ...form, amountInr: e.target.value })}
                        className="w-full p-2.5 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none"
                        placeholder="Custom amount in ₹"
                        required
                      />
                    </div>

                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">Kind Words / Message (Optional)</label>
                      <input
                        value={form.message}
                        onChange={(e) => setForm({ ...form, message: e.target.value })}
                        className="w-full p-2.5 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none"
                        placeholder="e.g. Wishing a speedy recovery! 🐾"
                      />
                    </div>

                    <div className="flex gap-2 pt-1">
                      <button
                        type="submit"
                        disabled={donating === c.id}
                        className="flex-1 bg-teal-600 hover:bg-teal-700 text-white text-sm font-bold py-2.5 rounded-xl shadow-md transition disabled:opacity-50"
                      >
                        {donating === c.id ? 'Processing...' : `Confirm ₹${form.amountInr || '0'}`}
                      </button>
                      <button
                        type="button"
                        onClick={() => setSelectedCaseId(null)}
                        className="px-4 py-2.5 border border-slate-300 text-slate-600 text-sm font-medium rounded-xl hover:bg-slate-50"
                      >
                        Cancel
                      </button>
                    </div>
                  </form>
                ) : (
                  <button
                    onClick={() => startDonation(c.id)}
                    className="mt-4 w-full bg-teal-600 hover:bg-teal-700 text-white text-sm font-bold py-2.5 rounded-xl shadow-sm transition"
                  >
                    Contribute to Case #{c.id} →
                  </button>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
