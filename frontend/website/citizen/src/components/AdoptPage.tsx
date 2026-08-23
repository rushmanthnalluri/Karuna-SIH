import React, { useEffect, useState } from 'react';
import { getOpenCases, applyForAdoption, subscribeToCaseUpdates } from '../api';

interface AdoptionFormState {
  applicantName: string;
  contact: string;
  reason: string;
}

const EMPTY_FORM: AdoptionFormState = {
  applicantName: '',
  contact: '',
  reason: '',
};

const getSpeciesEmoji = (species?: string) => {
  const s = (species || '').toLowerCase();
  if (s.includes('dog') || s.includes('pup')) return '🐕';
  if (s.includes('cat') || s.includes('kitten')) return '🐈';
  if (s.includes('cow') || s.includes('calf') || s.includes('cattle')) return '🐄';
  if (s.includes('bird') || s.includes('pigeon') || s.includes('parrot')) return '🐦';
  return '🐾';
};

export const AdoptPage: React.FC = () => {
  const [cases, setCases] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedCaseId, setSelectedCaseId] = useState<number | null>(null);
  const [submitting, setSubmitting] = useState<number | null>(null);
  const [form, setForm] = useState<AdoptionFormState>(EMPTY_FORM);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [showChecklist, setShowChecklist] = useState(false);

  const loadCases = (showLoading = false) => {
    if (showLoading) setLoading(true);
    getOpenCases()
      .then((all) => {
        const list = Array.isArray(all) ? all : [];
        setCases(list.filter((c: any) => c.status === 'discharged' || c.status === 'in_treatment' || c.status === 'at_clinic'));
      })
      .catch(() => setCases([]))
      .finally(() => {
        if (showLoading) setLoading(false);
      });
  };

  useEffect(() => {
    loadCases(true);
    return subscribeToCaseUpdates(() => loadCases(false));
  }, []);

  const startApplication = (caseId: number) => {
    setSelectedCaseId(caseId);
    setForm(EMPTY_FORM);
    setNotice('');
    setError('');
  };

  const handleApply = async (caseId: number) => {
    const applicantName = form.applicantName.trim();
    const contact = form.contact.trim();
    const reason = form.reason.trim();
    if (!applicantName || !contact || !reason) {
      setError('Please fill in your name, contact, and reason for adoption.');
      return;
    }
    setSubmitting(caseId);
    setNotice('');
    setError('');
    try {
      await applyForAdoption(caseId, { applicantName, contact, reason });
      loadCases(false);
      setNotice('Adoption application submitted successfully! Our NGO partner will reach out to schedule a meet & greet.');
      setSelectedCaseId(null);
      setForm(EMPTY_FORM);
    } catch (err: any) {
      setError(err.message || 'Failed to submit application.');
    } finally {
      setSubmitting(null);
    }
  };

  if (loading) {
    return (
      <div className="max-w-5xl mx-auto space-y-4">
        <div className="h-8 w-48 bg-slate-200 rounded-lg animate-pulse" />
        <div className="grid md:grid-cols-3 gap-4">
          {[1, 2, 3].map((n) => (
            <div key={n} className="bg-white rounded-2xl p-5 border border-slate-200 h-72 animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Header Banner */}
      <div className="bg-gradient-to-r from-teal-800 to-emerald-700 rounded-2xl p-6 text-white shadow-md flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className="text-3xl">🏡</span>
          <div>
            <h1 className="text-2xl font-bold font-adlam">Give a Healed Animal a Forever Home</h1>
            <p className="text-teal-100 text-sm mt-0.5">
              These brave animals have completed rescue treatment and are ready to be loved.
            </p>
          </div>
        </div>
        <button
          onClick={() => setShowChecklist(!showChecklist)}
          className="px-4 py-2 bg-white/10 hover:bg-white/20 border border-white/30 text-white rounded-xl text-xs font-semibold backdrop-blur-sm transition whitespace-nowrap"
        >
          {showChecklist ? 'Hide Adoption Criteria' : '📋 Adoption Criteria'}
        </button>
      </div>

      {showChecklist && (
        <div className="bg-white rounded-2xl p-5 border border-teal-200 shadow-sm animate-fade-in space-y-3">
          <h3 className="font-bold text-slate-800 text-sm flex items-center gap-2">
            <span>🐾</span>
            <span>Adopter Readiness Checklist</span>
          </h3>
          <div className="grid sm:grid-cols-2 gap-3 text-xs text-slate-600">
            <div className="flex items-start gap-2 bg-slate-50 p-2.5 rounded-lg">
              <span className="text-teal-600 font-bold">✓</span>
              <span>Must have stable housing with permission for pets</span>
            </div>
            <div className="flex items-start gap-2 bg-slate-50 p-2.5 rounded-lg">
              <span className="text-teal-600 font-bold">✓</span>
              <span>Commitment to regular vaccinations and veterinary checkups</span>
            </div>
            <div className="flex items-start gap-2 bg-slate-50 p-2.5 rounded-lg">
              <span className="text-teal-600 font-bold">✓</span>
              <span>Valid government identity proof required at handover</span>
            </div>
            <div className="flex items-start gap-2 bg-slate-50 p-2.5 rounded-lg">
              <span className="text-teal-600 font-bold">✓</span>
              <span>Open to periodic follow-up welfare calls from the rescue team</span>
            </div>
          </div>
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
          <div className="text-4xl mb-2">🐾</div>
          <h3 className="text-lg font-bold text-slate-800">No animals currently awaiting adoption</h3>
          <p className="text-sm text-slate-500 mt-1">
            As rescues complete their recovery and are discharged by veterinarians, they will appear here.
          </p>
        </div>
      ) : (
        <div className="grid sm:grid-cols-2 md:grid-cols-3 gap-6">
          {cases.map((c) => (
            <div
              key={c.id}
              className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm hover:shadow-md transition flex flex-col justify-between"
            >
              <div>
                <div className="relative mb-3">
                  {c.imageDataUrl ? (
                    <img src={c.imageDataUrl} alt="" className="w-full h-44 object-cover rounded-xl bg-slate-100" />
                  ) : (
                    <div className="w-full h-44 bg-teal-50 rounded-xl flex items-center justify-center text-6xl">
                      {getSpeciesEmoji(c.species)}
                    </div>
                  )}
                  <span className="absolute top-2.5 right-2.5 text-xs font-bold px-2.5 py-1 rounded-full uppercase bg-teal-600 text-white shadow-sm">
                    {c.status}
                  </span>
                </div>

                <div className="mb-2">
                  <span className="text-xs font-bold text-slate-400 uppercase">Case #{c.id}</span>
                  <h3 className="font-bold text-slate-800 text-base leading-tight">
                    {c.species ? c.species.toUpperCase() : 'Rescued Animal'}
                  </h3>
                  <p className="text-xs text-slate-600 font-medium mt-1 line-clamp-2">
                    {c.probableCondition || 'Fully treated & healthy'}
                  </p>
                </div>

                <p className="text-xs text-slate-500 flex items-center gap-1 mb-4">
                  <span>📍</span>
                  <span>{c.locationLabel || 'Vijayawada'}</span>
                </p>
              </div>

              {selectedCaseId === c.id ? (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    handleApply(c.id);
                  }}
                  className="mt-3 border-t border-slate-100 pt-3 space-y-3"
                >
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">Your Full Name</label>
                    <input
                      value={form.applicantName}
                      onChange={(e) => setForm({ ...form, applicantName: e.target.value })}
                      className="w-full p-2.5 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none"
                      placeholder="e.g. Rahul Verma"
                      required
                    />
                  </div>

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">Contact Phone / Email</label>
                    <input
                      value={form.contact}
                      onChange={(e) => setForm({ ...form, contact: e.target.value })}
                      className="w-full p-2.5 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none"
                      placeholder="Phone or email"
                      required
                    />
                  </div>

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">Why would you like to adopt?</label>
                    <textarea
                      value={form.reason}
                      onChange={(e) => setForm({ ...form, reason: e.target.value })}
                      className="w-full p-2.5 border border-slate-300 rounded-xl text-sm focus:ring-2 focus:ring-teal-500 outline-none"
                      rows={2}
                      placeholder="Describe your household and previous pet experience"
                      required
                    />
                  </div>

                  <div className="flex gap-2">
                    <button
                      type="submit"
                      disabled={submitting === c.id}
                      className="flex-1 bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-bold py-2.5 rounded-xl shadow-md transition disabled:opacity-50"
                    >
                      {submitting === c.id ? 'Sending...' : 'Submit Application 🐾'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setSelectedCaseId(null)}
                      className="px-3 py-2.5 border border-slate-300 text-slate-600 text-xs font-medium rounded-xl hover:bg-slate-50"
                    >
                      Cancel
                    </button>
                  </div>
                </form>
              ) : (
                <button
                  onClick={() => startApplication(c.id)}
                  className="mt-3 w-full bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-bold py-2.5 rounded-xl shadow-sm transition"
                >
                  Apply to Adopt →
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
