import React, { useCallback, useEffect, useRef, useState } from 'react';
import { getCases, getOpenCases, getMyCases, getDonations, subscribeToCaseUpdates } from '../api';

interface Props { user: any; onViewCase: (id: number) => void; }

const PIPELINE_STATUSES = ['reported', 'assigned', 'collected', 'at_clinic', 'in_treatment', 'discharged'] as const;

const STATUS_LABEL: Record<string, string> = {
  reported:     'Reported',
  assigned:     'Assigned',
  collected:    'Collected',
  at_clinic:    'At Clinic',
  in_treatment: 'In Treatment',
  discharged:   'Discharged',
};

const STATUS_COLOR: Record<string, string> = {
  reported:     'bg-slate-100 text-slate-600',
  assigned:     'bg-amber-100 text-amber-700',
  collected:    'bg-orange-100 text-orange-700',
  at_clinic:    'bg-purple-100 text-purple-700',
  in_treatment: 'bg-indigo-100 text-indigo-700',
  discharged:   'bg-emerald-100 text-emerald-700',
};

// ─── Animated count-up hook ──────────────────────────────────────────────────

function useCountUp(target: number, duration = 600) {
  const [value, setValue] = useState(0);
  const rafRef = useRef<number>();
  useEffect(() => {
    let start: number | null = null;
    const step = (ts: number) => {
      if (!start) start = ts;
      const progress = Math.min((ts - start) / duration, 1);
      setValue(Math.floor(progress * target));
      if (progress < 1) rafRef.current = requestAnimationFrame(step);
    };
    rafRef.current = requestAnimationFrame(step);
    return () => { if (rafRef.current) cancelAnimationFrame(rafRef.current); };
  }, [target, duration]);
  return value;
}

// ─── Stat card ───────────────────────────────────────────────────────────────

const STAT_META = [
  { key: 'total',       label: 'Total Cases',   border: 'border-blue-400',    icon: '📁', iconBg: 'bg-blue-50 text-blue-600' },
  { key: 'open',        label: 'Open',          border: 'border-amber-400',   icon: '🔓', iconBg: 'bg-amber-50 text-amber-600' },
  { key: 'unassigned',  label: 'Unassigned',    border: 'border-red-400',     icon: '⚠️', iconBg: 'bg-red-50 text-red-600' },
  { key: 'inTreatment', label: 'In Treatment',  border: 'border-purple-400',  icon: '🩺', iconBg: 'bg-purple-50 text-purple-600' },
  { key: 'recovered',   label: 'Recovered',     border: 'border-emerald-400', icon: '✅', iconBg: 'bg-emerald-50 text-emerald-600' },
] as const;

const StatCard: React.FC<{ meta: typeof STAT_META[number]; value: number; highlight: boolean }> = ({ meta, value, highlight }) => {
  const displayed = useCountUp(value);
  return (
    <div className={`bg-white rounded-2xl border-t-4 ${meta.border} shadow-sm p-5 transition-all duration-300 ${highlight ? 'ring-2 ring-teal-400 ring-offset-1' : ''}`}>
      <div className="flex items-start justify-between mb-3">
        <div className={`w-9 h-9 rounded-xl flex items-center justify-center text-base ${meta.iconBg}`}>
          {meta.icon}
        </div>
      </div>
      <p className="text-3xl font-bold text-slate-800 animate-count">{displayed}</p>
      <p className="text-sm text-slate-500 font-medium mt-1">{meta.label}</p>
    </div>
  );
};

// ─── Mini pipeline card ───────────────────────────────────────────────────────

const PipelineCard: React.FC<{ c: any; onClick: () => void }> = ({ c, onClick }) => (
  <button
    onClick={onClick}
    className="w-full text-left bg-white border border-slate-200 rounded-xl p-3 hover:border-teal-400 hover:shadow-sm transition-all duration-150 group"
  >
    <p className="text-xs font-bold text-slate-700 group-hover:text-teal-700">#{c.id}</p>
    <p className="text-xs text-slate-500 mt-0.5 truncate">{c.probableCondition || c.species}</p>
  </button>
);

// ─── Dashboard ────────────────────────────────────────────────────────────────

export const Dashboard: React.FC<Props> = ({ onViewCase }) => {
  const [allCases,  setAllCases]  = useState<any[]>([]);
  const [openCases, setOpenCases] = useState<any[]>([]);
  const [myCases,   setMyCases]   = useState<any[]>([]);
  const [loading,   setLoading]   = useState(true);
  const [highlight, setHighlight] = useState(false);

  const loadDashboard = useCallback((showLoading = false) => {
    if (showLoading) setLoading(true);
    return Promise.all([getCases(), getOpenCases(), getMyCases()])
      .then(([all, open, my]) => {
        setAllCases(all ?? []);
        setOpenCases(open ?? []);
        setMyCases(my ?? []);
      })
      .catch(() => {})
      .finally(() => { if (showLoading) setLoading(false); });
  }, []);

  useEffect(() => {
    loadDashboard(true);
    return subscribeToCaseUpdates(() => {
      void loadDashboard(false);
      setHighlight(true);
      setTimeout(() => setHighlight(false), 2000);
    });
  }, [loadDashboard]);

  if (loading) {
    return (
      <div className="space-y-6 animate-pulse">
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          {[...Array(5)].map((_, i) => <div key={i} className="h-28 bg-white rounded-2xl border border-slate-200" />)}
        </div>
        <div className="h-48 bg-white rounded-2xl border border-slate-200" />
        <div className="grid grid-cols-2 gap-4">
          <div className="h-64 bg-white rounded-2xl border border-slate-200" />
          <div className="h-64 bg-white rounded-2xl border border-slate-200" />
        </div>
      </div>
    );
  }

  // ── Compute stats ──
  const statusCounts: Record<string, number> = {};
  allCases.forEach((c: any) => { statusCounts[c.status] = (statusCounts[c.status] || 0) + 1; });

  const totals = {
    total:       allCases.length,
    open:        openCases.length,
    unassigned:  openCases.filter((c: any) => !c.responderName).length,
    inTreatment: statusCounts['in_treatment'] || 0,
    recovered:   statusCounts['discharged']   || 0,
  };

  const unassigned = openCases.filter((c: any) => !c.responderName);

  // Recent activity: sort allCases by updatedAt / createdAt, take last 5
  const recentActivity = [...allCases]
    .sort((a, b) => new Date(b.updatedAt || b.createdAt || 0).getTime() - new Date(a.updatedAt || a.createdAt || 0).getTime())
    .slice(0, 5);

  // Funding
  const totalDonations  = allCases.reduce((sum: number, c: any) => sum + (c.donations || []).reduce((s: number, d: any) => s + d.amountInr, 0), 0);
  const totalEstimated  = allCases.reduce((sum: number, c: any) => sum + (c.estimatedCostInr || 0), 0);
  const fundingPct      = totalEstimated > 0 ? Math.min(100, (totalDonations / totalEstimated) * 100) : 0;

  // Pipeline by status
  const byStatus: Record<string, any[]> = {};
  PIPELINE_STATUSES.forEach((s) => { byStatus[s] = allCases.filter((c: any) => c.status === s); });

  return (
    <div className="space-y-6 animate-fade-in">
      {/* ── Row 1: Stat cards ─────────────────────── */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
        {STAT_META.map((meta) => (
          <StatCard key={meta.key} meta={meta} value={totals[meta.key]} highlight={highlight} />
        ))}
      </div>

      {/* ── Row 2: Pipeline ───────────────────────── */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
        <h2 className="text-sm font-semibold text-slate-700 mb-4 flex items-center gap-2">
          <span className="text-base">🔄</span> Case Pipeline
        </h2>
        <div className="flex gap-3 overflow-x-auto pb-2">
          {PIPELINE_STATUSES.map((status) => {
            const cases = byStatus[status];
            return (
              <div key={status} className="min-w-[140px] flex-shrink-0">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    {STATUS_LABEL[status]}
                  </span>
                  <span className="text-xs font-bold bg-slate-100 text-slate-600 rounded-full w-5 h-5 flex items-center justify-center">
                    {cases.length}
                  </span>
                </div>
                <div className="space-y-2">
                  {cases.length === 0 ? (
                    <p className="text-center text-slate-300 text-xl py-4">—</p>
                  ) : (
                    cases.map((c: any) => (
                      <PipelineCard key={c.id} c={c} onClick={() => onViewCase(c.id)} />
                    ))
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* ── Row 3: Dispatch + Recent Activity ────── */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Needs Dispatch */}
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-semibold text-slate-700 flex items-center gap-2">
              <span>⚠️</span> Needs Dispatch
            </h2>
            {unassigned.length > 0 && (
              <span className="text-xs font-bold bg-red-100 text-red-700 px-2 py-0.5 rounded-full">
                {unassigned.length} pending
              </span>
            )}
          </div>
          {unassigned.length === 0 ? (
            <div className="text-center py-8 text-slate-400">
              <div className="text-3xl mb-2">✅</div>
              <p className="text-sm font-medium">All cases assigned</p>
            </div>
          ) : (
            <div className="space-y-2">
              {unassigned.slice(0, 5).map((c: any) => (
                <button
                  key={c.id}
                  onClick={() => onViewCase(c.id)}
                  className="w-full text-left flex items-center justify-between p-3 rounded-xl hover:bg-slate-50 border border-slate-100 hover:border-teal-200 transition-all group"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-bold text-slate-700 group-hover:text-teal-700">#{c.id}</span>
                      <span className="text-xs text-slate-400">{c.species}</span>
                    </div>
                    <p className="text-xs text-slate-500 truncate mt-0.5">{c.probableCondition}</p>
                  </div>
                  <span className="text-xs text-slate-400 shrink-0 ml-3">{c.locationLabel}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Recent Activity */}
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <h2 className="text-sm font-semibold text-slate-700 mb-4 flex items-center gap-2">
            <span>🕐</span> Recent Activity
          </h2>
          {recentActivity.length === 0 ? (
            <p className="text-sm text-slate-400 text-center py-8">No recent activity</p>
          ) : (
            <div className="space-y-3">
              {recentActivity.map((c: any) => {
                const ts = c.updatedAt || c.createdAt;
                const dateStr = ts ? new Date(ts).toLocaleString('en-IN', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' }) : '';
                return (
                  <button
                    key={c.id}
                    onClick={() => onViewCase(c.id)}
                    className="w-full text-left flex items-center justify-between gap-3 hover:bg-slate-50 rounded-xl p-2 -mx-2 transition-colors"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className={`shrink-0 text-xs font-semibold px-2 py-0.5 rounded-full ${STATUS_COLOR[c.status] || 'bg-slate-100 text-slate-600'}`}>
                        {STATUS_LABEL[c.status] || c.status}
                      </div>
                      <span className="text-sm text-slate-600 truncate font-medium">#{c.id} — {c.species}</span>
                    </div>
                    <span className="text-xs text-slate-400 shrink-0">{dateStr}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* ── Funding progress ───────────────────────── */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm font-semibold text-slate-700 flex items-center gap-2">
            <span>💰</span> Funding Progress
          </h2>
          <span className="text-sm font-bold text-teal-700">{fundingPct.toFixed(1)}%</span>
        </div>
        <div className="flex justify-between text-xs text-slate-500 mb-2">
          <span>₹{totalDonations.toLocaleString('en-IN')} raised</span>
          <span>Goal: ₹{totalEstimated.toLocaleString('en-IN')}</span>
        </div>
        <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden">
          <div
            className="h-full bg-gradient-to-r from-teal-500 to-teal-400 rounded-full transition-all duration-700"
            style={{ width: `${fundingPct}%` }}
          />
        </div>
        <div className="flex justify-between text-xs text-slate-400 mt-1.5">
          <span>{allCases.filter((c: any) => (c.donations || []).length > 0).length} cases funded</span>
          <span>{allCases.length} total cases</span>
        </div>
      </div>
    </div>
  );
};
