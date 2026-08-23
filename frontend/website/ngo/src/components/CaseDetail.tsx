import React, { useEffect, useState, useCallback } from 'react';
import {
  getCase, assignCase, advanceCase, addNote,
  getResponders, updateAdoptionStatus,
  subscribeToCaseUpdates, getPainIndex,
} from '../api';

interface Props { caseId: number; onBack: () => void; user: any; }

// ─── Status workflow ──────────────────────────────────────────────────────────

const STATUS_ACTIONS: Record<string, { next: string; label: string; color: string }[]> = {
  reported:     [{ next: 'assigned',     label: 'Dispatch to rescue →',  color: 'bg-amber-600 hover:bg-amber-700' }],
  assigned:     [{ next: 'collected',    label: 'Mark collected →',       color: 'bg-orange-600 hover:bg-orange-700' }],
  collected:    [{ next: 'at_clinic',    label: 'Send to clinic →',       color: 'bg-purple-600 hover:bg-purple-700' }],
  at_clinic:    [{ next: 'in_treatment', label: 'Start treatment →',      color: 'bg-indigo-600 hover:bg-indigo-700' }],
  in_treatment: [{ next: 'discharged',   label: 'Mark as recovered →',    color: 'bg-emerald-600 hover:bg-emerald-700' }],
};

const TIMELINE_STEPS = [
  { key: 'reported',     label: 'Reported' },
  { key: 'assigned',     label: 'Assigned' },
  { key: 'collected',    label: 'Collected' },
  { key: 'at_clinic',    label: 'At Clinic' },
  { key: 'in_treatment', label: 'Treatment' },
  { key: 'discharged',   label: 'Discharged' },
];

const STEP_ORDER = TIMELINE_STEPS.map((s) => s.key);

const SEVERITY_BADGE: Record<string, string> = {
  critical: 'bg-red-100 text-red-700',
  urgent:   'bg-orange-100 text-orange-700',
  mild:     'bg-green-100 text-green-700',
};

const STATUS_BADGE: Record<string, string> = {
  reported:     'bg-slate-100 text-slate-600',
  assigned:     'bg-amber-100 text-amber-700',
  collected:    'bg-orange-100 text-orange-700',
  at_clinic:    'bg-purple-100 text-purple-700',
  in_treatment: 'bg-indigo-100 text-indigo-700',
  discharged:   'bg-emerald-100 text-emerald-700',
};

const SPECIES_EMOJI: Record<string, string> = {
  dog: '🐕', cat: '🐈', cow: '🐄', bird: '🐦', monkey: '🐒', horse: '🐎',
};

// ─── GCPS Selectors config ────────────────────────────────────────────────────

const GCPS_OPTS = [
  {
    label: 'Kennel Posture',
    opts: [{ v: 0, l: 'Quiet' }, { v: 1, l: 'Crying / whimpering' }],
  },
  {
    label: 'Attention to Pain Site',
    opts: [{ v: 0, l: 'Ignoring' }, { v: 1, l: 'Looking' }, { v: 2, l: 'Licking' }, { v: 3, l: 'Rubbing' }],
  },
  {
    label: 'Mobility / Walking',
    opts: [{ v: 0, l: 'Normal' }, { v: 1, l: 'Lame' }, { v: 2, l: 'Slow & Reluctant' }, { v: 3, l: 'Stiff' }, { v: 4, l: 'Refuses to move' }],
  },
  {
    label: 'Response to Touch',
    opts: [{ v: 0, l: 'Do nothing' }, { v: 1, l: 'Look round' }, { v: 2, l: 'Flinch' }, { v: 3, l: 'Growl / guard' }, { v: 4, l: 'Snap' }, { v: 5, l: 'Cry' }],
  },
];

// ─── Section card wrapper ─────────────────────────────────────────────────────

const Card: React.FC<{ children: React.ReactNode; className?: string }> = ({ children, className = '' }) => (
  <div className={`bg-white rounded-2xl border border-slate-200 shadow-sm p-5 ${className}`}>
    {children}
  </div>
);

const CardTitle: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <h3 className="text-sm font-semibold text-slate-700 mb-4">{children}</h3>
);

// ─── Status Timeline ──────────────────────────────────────────────────────────

const StatusTimeline: React.FC<{ status: string }> = ({ status }) => {
  const currentIdx = STEP_ORDER.indexOf(status);
  return (
    <div className="flex items-center w-full overflow-x-auto py-2">
      {TIMELINE_STEPS.map((step, i) => {
        const done    = i < currentIdx;
        const current = i === currentIdx;
        const future  = i > currentIdx;
        return (
          <React.Fragment key={step.key}>
            <div className="flex flex-col items-center shrink-0">
              <div
                className={`relative w-7 h-7 rounded-full border-2 flex items-center justify-center transition-all duration-300 ${
                  done    ? 'bg-teal-500 border-teal-500' :
                  current ? 'bg-teal-500 border-teal-500' :
                            'bg-white border-slate-300'
                }`}
              >
                {done && (
                  <svg className="w-3.5 h-3.5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M5 13l4 4L19 7" />
                  </svg>
                )}
                {current && (
                  <>
                    <div className="w-2.5 h-2.5 bg-white rounded-full" />
                    <span className="absolute inset-0 rounded-full animate-ping bg-teal-400 opacity-30" />
                  </>
                )}
              </div>
              <span className={`text-[10px] font-medium mt-1.5 whitespace-nowrap ${
                current ? 'text-teal-700' : future ? 'text-slate-400' : 'text-teal-600'
              }`}>
                {step.label}
              </span>
            </div>
            {i < TIMELINE_STEPS.length - 1 && (
              <div className={`flex-1 h-0.5 mx-1 min-w-[12px] rounded-full ${done ? 'bg-teal-400' : 'bg-slate-200'}`} />
            )}
          </React.Fragment>
        );
      })}
    </div>
  );
};

// ─── CaseDetail ───────────────────────────────────────────────────────────────

export const CaseDetail: React.FC<Props> = ({ caseId, onBack, user }) => {
  const [c,            setCase]        = useState<any>(null);
  const [responders,   setResponders]  = useState<any[]>([]);
  const [loading,      setLoading]     = useState(true);
  const [noteText,     setNoteText]    = useState('');
  const [actionLoading, setActionLoading] = useState(false);

  // Pain assessment state
  const [gcpsVals,    setGcpsVals]    = useState([0, 0, 0, 0]);
  const [temp,        setTemp]        = useState('');
  const [hr,          setHr]          = useState('');
  const [painResult,  setPainResult]  = useState<any>(null);
  const [painLoading, setPainLoading] = useState(false);

  const load = useCallback((showLoading = true) => {
    if (showLoading) setLoading(true);
    return Promise.all([getCase(caseId), getResponders()])
      .then(([cData, rData]) => { setCase(cData); setResponders(rData ?? []); })
      .catch(() => {})
      .finally(() => { if (showLoading) setLoading(false); });
  }, [caseId]);

  useEffect(() => {
    load(true);
    return subscribeToCaseUpdates(() => { void load(false); });
  }, [load]);

  const handleAdvance = async (event: string) => {
    setActionLoading(true);
    try { await advanceCase(caseId, event); await load(false); }
    catch (err: any) { alert(err.message); }
    finally { setActionLoading(false); }
  };

  const handleAssign = async (responderId: number) => {
    setActionLoading(true);
    try { await assignCase(caseId, responderId); await load(false); }
    catch (err: any) { alert(err.message); }
    finally { setActionLoading(false); }
  };

  const handleAddNote = async () => {
    if (!noteText.trim()) return;
    setActionLoading(true);
    try { await addNote(caseId, noteText); setNoteText(''); await load(false); }
    catch (err: any) { alert(err.message); }
    finally { setActionLoading(false); }
  };

  const handleAdoptionDecision = async (applicationId: number, status: 'approved' | 'rejected') => {
    setActionLoading(true);
    try { await updateAdoptionStatus(applicationId, status); await load(false); }
    catch (err: any) { alert(err.message); }
    finally { setActionLoading(false); }
  };

  const handlePainAssess = async () => {
    setPainLoading(true);
    try {
      const data = await getPainIndex({
        breed: 'unknown_breed',
        species: c?.species || 'dog',
        gcps1: gcpsVals[0],
        gcps2: gcpsVals[1],
        gcps3: gcpsVals[2],
        gcps4: gcpsVals[3],
        temperature: temp ? parseFloat(temp) : undefined,
        heartRate:   hr   ? parseFloat(hr)   : undefined,
      });
      setPainResult(data);
    } catch (err: any) {
      alert(err.message);
    } finally {
      setPainLoading(false);
    }
  };

  // ── Loading / error states ──
  if (loading) {
    return (
      <div className="space-y-4 animate-pulse">
        <div className="h-8 w-32 bg-slate-200 rounded-lg" />
        <div className="flex gap-6">
          <div className="flex-1 space-y-4">
            <div className="h-64 bg-white rounded-2xl border border-slate-200" />
            <div className="h-24 bg-white rounded-2xl border border-slate-200" />
            <div className="h-40 bg-white rounded-2xl border border-slate-200" />
          </div>
          <div className="w-80 space-y-4">
            <div className="h-32 bg-white rounded-2xl border border-slate-200" />
            <div className="h-48 bg-white rounded-2xl border border-slate-200" />
            <div className="h-64 bg-white rounded-2xl border border-slate-200" />
          </div>
        </div>
      </div>
    );
  }

  if (!c) return (
    <div className="text-center py-16 text-slate-500">
      <div className="text-4xl mb-3">🔍</div>
      <p className="font-medium">Case not found.</p>
      <button onClick={onBack} className="mt-4 text-teal-600 text-sm hover:underline">← Back to cases</button>
    </div>
  );

  // ── Derived data ──
  const actions      = STATUS_ACTIONS[c.status] || [];
  const parsedNotes: string[] = Array.isArray(c.notes) ? c.notes : (() => {
    try { return JSON.parse(c.notes || '[]'); } catch { return typeof c.notes === 'string' && c.notes ? [c.notes] : []; }
  })();
  const parsedFirstAid: string[] = Array.isArray(c.firstAidSteps) ? c.firstAidSteps : (() => {
    try { return JSON.parse(c.firstAidSteps || '[]'); } catch { return []; }
  })();
  const donations = c.donations || [];
  const adoptions = c.adoptions || c.adoptionApplications || [];

  const totalDonated   = donations.reduce((s: number, d: any) => s + d.amountInr, 0);
  const fundingPct     = c.estimatedCostInr > 0 ? Math.min(100, (totalDonated / c.estimatedCostInr) * 100) : 0;
  const speciesEmoji   = SPECIES_EMOJI[c.species?.toLowerCase()] || '🐾';

  const painBarWidth   = painResult
    ? painResult.painLevel === 'severe'   ? 100
    : painResult.painLevel === 'moderate' ? 65
    : 30
    : 0;
  const painBarColor   = painResult
    ? painResult.painLevel === 'severe'   ? 'bg-red-500'
    : painResult.painLevel === 'moderate' ? 'bg-amber-400'
    : 'bg-emerald-500'
    : 'bg-teal-500';

  return (
    <div className="space-y-4 animate-fade-in">
      {/* Back button */}
      <button
        onClick={onBack}
        className="inline-flex items-center gap-1.5 text-sm font-medium text-teal-600 hover:text-teal-800 transition-colors"
      >
        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
        </svg>
        Back to cases
      </button>

      {/* ── Two-column layout ── */}
      <div className="flex gap-5 flex-wrap lg:flex-nowrap items-start">

        {/* ══ LEFT COLUMN ══════════════════════════════════════════════════ */}
        <div className="flex-1 min-w-0 space-y-4">

          {/* Case header card */}
          <Card>
            {/* Image or emoji placeholder */}
            {c.imageDataUrl ? (
              <img
                src={c.imageDataUrl}
                alt={`Case #${c.id}`}
                className="w-full max-h-64 object-cover rounded-xl mb-4 bg-slate-100"
              />
            ) : (
              <div className="w-full h-36 bg-teal-50 rounded-xl mb-4 flex items-center justify-center">
                <span className="text-6xl select-none">{speciesEmoji}</span>
              </div>
            )}

            {/* Title row */}
            <div className="flex items-start justify-between gap-3 mb-3">
              <div>
                <h1 className="text-xl font-bold text-slate-800">Case #{c.id}</h1>
                <p className="text-sm text-slate-500 mt-0.5">
                  Reported {new Date(c.createdAt || Date.now()).toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' })}
                  {c.reporterName && (
                    <> · <span className="inline-flex items-center gap-1"><span>👤</span>{c.reporterName}</span></>
                  )}
                </p>
              </div>
              <div className="flex gap-2 shrink-0">
                <span className={`text-xs font-semibold px-2.5 py-1 rounded-full ${SEVERITY_BADGE[c.severity] || 'bg-slate-100 text-slate-600'}`}>
                  {c.severity || 'unknown'}
                </span>
                <span className={`text-xs font-semibold px-2.5 py-1 rounded-full ${STATUS_BADGE[c.status] || 'bg-slate-100 text-slate-600'}`}>
                  {(c.status || '').replace(/_/g, ' ')}
                </span>
              </div>
            </div>

            {/* Species + location row */}
            <div className="flex flex-wrap gap-3 text-sm text-slate-600 mb-4">
              <span className="flex items-center gap-1.5 bg-slate-50 rounded-lg px-3 py-1.5">
                <span>{speciesEmoji}</span>
                <span className="capitalize font-medium">{c.species || '—'}</span>
              </span>
              {c.locationLabel && (
                <span className="flex items-center gap-1.5 bg-slate-50 rounded-lg px-3 py-1.5">
                  <svg className="w-3.5 h-3.5 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17.657 16.657L13.414 20.9a1.998 1.998 0 01-2.827 0l-4.244-4.243a8 8 0 1111.314 0z" />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 11a3 3 0 11-6 0 3 3 0 016 0z" />
                  </svg>
                  {c.locationLabel}
                </span>
              )}
              {c.responderName && (
                <span className="flex items-center gap-1.5 bg-teal-50 text-teal-700 rounded-lg px-3 py-1.5">
                  <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                  </svg>
                  <span className="font-medium">{c.responderName}</span>
                </span>
              )}
            </div>

            {c.probableCondition && (
              <p className="text-sm text-slate-700 bg-slate-50 rounded-xl p-3">
                <span className="font-semibold text-slate-600">Condition: </span>{c.probableCondition}
              </p>
            )}
          </Card>

          {/* Status timeline */}
          <Card>
            <CardTitle>Status Timeline</CardTitle>
            <StatusTimeline status={c.status} />
          </Card>

          {/* First aid steps */}
          {parsedFirstAid.length > 0 && (
            <div className="bg-amber-50 border border-amber-200 rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-amber-800 mb-3 flex items-center gap-2">
                <span>🩹</span> First Aid Steps
              </h3>
              <ol className="space-y-2 list-none">
                {parsedFirstAid.map((step, i) => (
                  <li key={i} className="flex items-start gap-3 text-sm text-amber-900">
                    <span className="shrink-0 w-5 h-5 rounded-full bg-amber-200 text-amber-800 text-xs font-bold flex items-center justify-center mt-0.5">
                      {i + 1}
                    </span>
                    <span>{step}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}

          {/* Notes section */}
          <Card>
            <CardTitle>📝 Notes</CardTitle>
            {parsedNotes.length === 0 ? (
              <p className="text-xs text-slate-400 mb-3">No notes yet. Add the first note below.</p>
            ) : (
              <div className="space-y-2 mb-4 max-h-48 overflow-y-auto">
                {parsedNotes.map((n, i) => (
                  <div key={i} className="bg-slate-50 border border-slate-100 rounded-xl p-3 text-sm text-slate-700 leading-relaxed">
                    {n}
                  </div>
                ))}
              </div>
            )}
            <div className="flex gap-2">
              <input
                value={noteText}
                onChange={(e) => setNoteText(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleAddNote(); } }}
                placeholder="Add a note… (Enter to submit)"
                className="flex-1 px-3.5 py-2.5 border border-slate-300 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-teal-500 focus:border-transparent"
              />
              <button
                onClick={handleAddNote}
                disabled={actionLoading || !noteText.trim()}
                className="px-4 py-2.5 bg-teal-600 hover:bg-teal-700 text-white text-sm font-medium rounded-xl disabled:opacity-50 transition-colors"
              >
                Add
              </button>
            </div>
          </Card>
        </div>

        {/* ══ RIGHT COLUMN ═════════════════════════════════════════════════ */}
        <div className="w-80 shrink-0 space-y-4">

          {/* Status Actions */}
          {actions.length > 0 && (
            <Card>
              <CardTitle>⚡ Status Actions</CardTitle>
              <div className="space-y-2">
                {actions.map((a) => (
                  <button
                    key={a.next}
                    onClick={() => handleAdvance(a.next)}
                    disabled={actionLoading}
                    className={`w-full text-white text-sm font-semibold py-3 rounded-xl disabled:opacity-50 transition-all shadow-sm ${a.color}`}
                  >
                    {actionLoading ? (
                      <span className="flex items-center justify-center gap-2">
                        <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                        </svg>
                        Processing…
                      </span>
                    ) : a.label}
                  </button>
                ))}
              </div>
            </Card>
          )}

          {/* Assign Responder */}
          {(!c.responderName || user.role === 'NGO') && (
            <Card>
              <CardTitle>
                👤 {c.responderName ? 'Reassign Responder' : 'Assign Responder'}
              </CardTitle>
              <label htmlFor="case-responder" className="block text-xs font-medium text-slate-500 mb-2">
                Choose responder
              </label>
              <select
                id="case-responder"
                onChange={(e) => { const v = parseInt(e.target.value); if (v) handleAssign(v); }}
                disabled={actionLoading}
                className="w-full px-3 py-2.5 border border-slate-300 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-teal-500 bg-white appearance-none cursor-pointer"
                defaultValue=""
                aria-label="Choose responder"
              >
                <option value="" disabled>Select a responder…</option>
                {responders.map((r: any) => (
                  <option key={r.id} value={r.id}>{r.name} ({r.email})</option>
                ))}
              </select>
            </Card>
          )}

          {/* Pain Assessment */}
          <Card>
            <CardTitle>🩺 Pain Index Assessment</CardTitle>
            <div className="space-y-3">
              {GCPS_OPTS.map((g, idx) => (
                <div key={idx}>
                  <label className="block text-xs font-medium text-slate-500 mb-1">{g.label}</label>
                  <select
                    value={gcpsVals[idx]}
                    onChange={(e) => {
                      const next = [...gcpsVals];
                      next[idx] = parseInt(e.target.value);
                      setGcpsVals(next);
                    }}
                    aria-label={g.label}
                    className="w-full px-3 py-2 border border-slate-300 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-teal-500 bg-white appearance-none cursor-pointer"
                  >
                    {g.opts.map((o) => (
                      <option key={o.v} value={o.v}>{o.l} ({o.v})</option>
                    ))}
                  </select>
                </div>
              ))}

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-xs font-medium text-slate-500 mb-1">Temp (°C)</label>
                  <input
                    type="number"
                    placeholder="38.5"
                    value={temp}
                    onChange={(e) => setTemp(e.target.value)}
                    className="w-full px-3 py-2 border border-slate-300 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-500 mb-1">HR (bpm)</label>
                  <input
                    type="number"
                    placeholder="100"
                    value={hr}
                    onChange={(e) => setHr(e.target.value)}
                    className="w-full px-3 py-2 border border-slate-300 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
              </div>

              <button
                onClick={handlePainAssess}
                disabled={painLoading}
                className="w-full bg-teal-600 hover:bg-teal-700 text-white text-sm font-semibold py-2.5 rounded-xl disabled:opacity-50 transition-colors flex items-center justify-center gap-2"
              >
                {painLoading ? (
                  <>
                    <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                    Evaluating…
                  </>
                ) : 'Assess Pain Index'}
              </button>

              {painResult && (
                <div className={`rounded-xl border p-3.5 ${
                  painResult.painLevel === 'severe'   ? 'bg-red-50 border-red-200' :
                  painResult.painLevel === 'moderate' ? 'bg-amber-50 border-amber-200' :
                                                        'bg-emerald-50 border-emerald-200'
                }`}>
                  <div className="flex items-center justify-between mb-2">
                    <p className={`text-sm font-bold ${
                      painResult.painLevel === 'severe'   ? 'text-red-700' :
                      painResult.painLevel === 'moderate' ? 'text-amber-700' :
                                                            'text-emerald-700'
                    }`}>
                      {painResult.painLevel?.toUpperCase()} PAIN
                    </p>
                    {painResult.confidence != null && (
                      <span className="text-xs text-slate-400">{(painResult.confidence * 100).toFixed(0)}% confidence</span>
                    )}
                  </div>
                  {/* Score bar */}
                  <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden mb-2">
                    <div
                      className={`h-full rounded-full transition-all duration-700 ${painBarColor}`}
                      style={{ width: `${painBarWidth}%` }}
                    />
                  </div>
                  {painResult.advice && (
                    <p className="text-xs text-slate-600 leading-relaxed">{painResult.advice}</p>
                  )}
                </div>
              )}
            </div>
          </Card>

          {/* Donations */}
          <Card>
            <CardTitle>💰 Donations</CardTitle>
            {donations.length === 0 ? (
              <p className="text-xs text-slate-400">No donations yet.</p>
            ) : (
              <div className="space-y-2 max-h-44 overflow-y-auto mb-3">
                {donations.map((d: any) => (
                  <div key={d.id} className="flex justify-between items-center text-sm">
                    <span className="text-slate-600 truncate mr-2">{d.donorName || 'Anonymous'}</span>
                    <span className="font-semibold text-teal-700 shrink-0">₹{d.amountInr?.toLocaleString('en-IN')}</span>
                  </div>
                ))}
              </div>
            )}
            {/* Progress bar */}
            {c.estimatedCostInr > 0 && (
              <div className="mt-2">
                <div className="flex justify-between text-xs text-slate-500 mb-1">
                  <span>₹{totalDonated.toLocaleString('en-IN')} raised</span>
                  <span>Goal ₹{c.estimatedCostInr.toLocaleString('en-IN')}</span>
                </div>
                <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-teal-500 rounded-full transition-all duration-500"
                    style={{ width: `${fundingPct}%` }}
                  />
                </div>
              </div>
            )}
            <div className="mt-2 text-sm font-semibold text-slate-700 pt-2 border-t border-slate-100">
              Total: ₹{totalDonated.toLocaleString('en-IN')}
            </div>
          </Card>

          {/* Adoption Applications */}
          <Card>
            <CardTitle>🏠 Adoption Applications</CardTitle>
            {adoptions.length === 0 ? (
              <p className="text-xs text-slate-400">No applications yet.</p>
            ) : (
              <div className="space-y-3">
                {adoptions.map((a: any) => (
                  <div key={a.id} className="border border-slate-100 rounded-xl p-3 space-y-1.5">
                    <p className="text-sm font-semibold text-slate-700">{a.applicantName}</p>
                    {a.contact && <p className="text-xs text-slate-500">{a.contact}</p>}
                    {a.reason && (
                      <p className="text-xs text-slate-600 italic line-clamp-2">"{a.reason}"</p>
                    )}
                    <div className="flex items-center gap-2 pt-1">
                      <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                        a.status === 'approved' ? 'bg-emerald-100 text-emerald-700' :
                        a.status === 'rejected' ? 'bg-red-100 text-red-700' :
                                                  'bg-blue-100 text-blue-700'
                      }`}>
                        {a.status}
                      </span>
                      {a.status === 'pending' && (
                        <div className="ml-auto flex gap-1.5">
                          <button
                            onClick={() => handleAdoptionDecision(a.id, 'approved')}
                            disabled={actionLoading}
                            className="px-2.5 py-1 text-xs font-medium rounded-lg bg-emerald-600 text-white hover:bg-emerald-700 disabled:opacity-50 transition-colors"
                          >
                            Approve
                          </button>
                          <button
                            onClick={() => handleAdoptionDecision(a.id, 'rejected')}
                            disabled={actionLoading}
                            className="px-2.5 py-1 text-xs font-medium rounded-lg bg-red-600 text-white hover:bg-red-700 disabled:opacity-50 transition-colors"
                          >
                            Reject
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
};
