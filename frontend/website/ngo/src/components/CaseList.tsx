import React, { useEffect, useState, useMemo } from 'react';
import { getCases, subscribeToCaseUpdates } from '../api';

interface Props { onViewCase: (id: number) => void; }

const STATUSES = ['all', 'reported', 'assigned', 'collected', 'at_clinic', 'in_treatment', 'discharged'] as const;
const SEVERITIES = ['all', 'mild', 'urgent', 'critical'] as const;

const STATUS_BADGE: Record<string, string> = {
  reported:     'bg-slate-100 text-slate-600',
  assigned:     'bg-amber-100 text-amber-700',
  collected:    'bg-orange-100 text-orange-700',
  at_clinic:    'bg-purple-100 text-purple-700',
  in_treatment: 'bg-indigo-100 text-indigo-700',
  discharged:   'bg-emerald-100 text-emerald-700',
};

const SEVERITY_BADGE: Record<string, string> = {
  critical: 'bg-red-100 text-red-700',
  urgent:   'bg-orange-100 text-orange-700',
  mild:     'bg-green-100 text-green-700',
};

const PAGE_SIZE = 10;

type SortKey   = 'id' | 'status' | 'severity' | 'species' | 'probableCondition' | 'locationLabel' | 'responderName' | 'createdAt';
type SortDir   = 'asc' | 'desc';

const SEVERITY_ORDER: Record<string, number> = { critical: 3, urgent: 2, mild: 1 };

function sortCases(cases: any[], key: SortKey, dir: SortDir): any[] {
  return [...cases].sort((a, b) => {
    let va = a[key] ?? '';
    let vb = b[key] ?? '';
    if (key === 'severity') {
      va = SEVERITY_ORDER[va] ?? 0;
      vb = SEVERITY_ORDER[vb] ?? 0;
    } else if (key === 'id') {
      va = Number(va); vb = Number(vb);
    }
    if (va < vb) return dir === 'asc' ? -1 : 1;
    if (va > vb) return dir === 'asc' ? 1 : -1;
    return 0;
  });
}

// ─── Sort header cell ────────────────────────────────────────────────────────

const Th: React.FC<{
  label: string;
  sortKey: SortKey;
  current: SortKey;
  dir: SortDir;
  onSort: (k: SortKey) => void;
}> = ({ label, sortKey, current, dir, onSort }) => (
  <th
    className="p-3 font-medium text-slate-500 text-left cursor-pointer select-none whitespace-nowrap hover:text-teal-700 transition-colors"
    onClick={() => onSort(sortKey)}
  >
    <span className="inline-flex items-center gap-1">
      {label}
      {current === sortKey ? (
        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d={dir === 'asc' ? 'M5 15l7-7 7 7' : 'M19 9l-7 7-7-7'} />
        </svg>
      ) : (
        <svg className="w-3.5 h-3.5 opacity-20" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 9l4-4 4 4M8 15l4 4 4-4" />
        </svg>
      )}
    </span>
  </th>
);

// ─── CaseList ─────────────────────────────────────────────────────────────────

export const CaseList: React.FC<Props> = ({ onViewCase }) => {
  const [cases,    setCases]   = useState<any[]>([]);
  const [loading,  setLoading] = useState(true);

  // Filters
  const [search,   setSearch]   = useState('');
  const [status,   setStatus]   = useState<string>('all');
  const [severity, setSeverity] = useState<string>('all');

  // Sorting
  const [sortKey, setSortKey] = useState<SortKey>('id');
  const [sortDir, setSortDir] = useState<SortDir>('desc');

  // Pagination
  const [page, setPage] = useState(1);

  useEffect(() => {
    const load = (showLoading = false) => {
      if (showLoading) setLoading(true);
      getCases()
        .then((data) => setCases(data ?? []))
        .catch(() => {})
        .finally(() => { if (showLoading) setLoading(false); });
    };
    load(true);
    return subscribeToCaseUpdates(() => load(false));
  }, []);

  // Reset page when filters change
  useEffect(() => { setPage(1); }, [search, status, severity, sortKey, sortDir]);

  const filtered = useMemo(() => {
    const q = search.toLowerCase();
    const base = cases.filter((c: any) => {
      if (status !== 'all' && c.status !== status) return false;
      if (severity !== 'all' && c.severity !== severity) return false;
      if (q && !(
        (c.probableCondition || '').toLowerCase().includes(q) ||
        (c.locationLabel    || '').toLowerCase().includes(q) ||
        (c.species          || '').toLowerCase().includes(q)
      )) return false;
      return true;
    });
    return sortCases(base, sortKey, sortDir);
  }, [cases, search, status, severity, sortKey, sortDir]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const paginated  = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  const handleSort = (key: SortKey) => {
    if (key === sortKey) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else { setSortKey(key); setSortDir('asc'); }
  };

  const resetFilters = () => { setSearch(''); setStatus('all'); setSeverity('all'); };

  // ── Loading skeleton ──
  if (loading) {
    return (
      <div className="space-y-4 animate-pulse">
        <div className="h-10 bg-white rounded-xl border border-slate-200 w-full" />
        <div className="bg-white rounded-2xl border border-slate-200 overflow-hidden">
          <div className="p-3 bg-slate-50 border-b border-slate-200 h-10" />
          {[...Array(5)].map((_, i) => (
            <div key={i} className="h-12 border-b border-slate-100 flex items-center px-3 gap-4">
              <div className="h-4 w-10 bg-slate-200 rounded" />
              <div className="h-4 w-20 bg-slate-200 rounded" />
              <div className="h-4 w-32 bg-slate-200 rounded" />
              <div className="h-4 w-24 bg-slate-200 rounded" />
            </div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4 animate-fade-in">
      {/* ── Filters row ───────────────────────────── */}
      <div className="flex flex-wrap gap-3 items-center">
        {/* Search */}
        <div className="relative flex-1 min-w-[180px]">
          <svg className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-4.35-4.35M17 11A6 6 0 115 11a6 6 0 0112 0z" />
          </svg>
          <input
            type="text"
            placeholder="Search condition, location, species…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-9 pr-4 py-2.5 text-sm border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-teal-500 focus:border-transparent bg-white"
          />
        </div>

        {/* Status */}
        <select
          value={status}
          onChange={(e) => setStatus(e.target.value)}
          aria-label="Filter by status"
          className="px-3 py-2.5 text-sm border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-teal-500 bg-white appearance-none cursor-pointer pr-8"
        >
          {STATUSES.map((s) => (
            <option key={s} value={s}>{s === 'all' ? 'All Statuses' : s.replace(/_/g, ' ')}</option>
          ))}
        </select>

        {/* Severity */}
        <select
          value={severity}
          onChange={(e) => setSeverity(e.target.value)}
          aria-label="Filter by severity"
          className="px-3 py-2.5 text-sm border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-teal-500 bg-white appearance-none cursor-pointer pr-8"
        >
          {SEVERITIES.map((s) => (
            <option key={s} value={s}>{s === 'all' ? 'All Severities' : s.charAt(0).toUpperCase() + s.slice(1)}</option>
          ))}
        </select>

        <span className="text-xs text-slate-400 font-medium ml-1">{filtered.length} result{filtered.length !== 1 ? 's' : ''}</span>
      </div>

      {/* ── Table ─────────────────────────────────── */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 border-b border-slate-200">
              <tr>
                <Th label="#"         sortKey="id"               current={sortKey} dir={sortDir} onSort={handleSort} />
                <Th label="Status"    sortKey="status"           current={sortKey} dir={sortDir} onSort={handleSort} />
                <Th label="Severity"  sortKey="severity"         current={sortKey} dir={sortDir} onSort={handleSort} />
                <Th label="Species"   sortKey="species"          current={sortKey} dir={sortDir} onSort={handleSort} />
                <Th label="Condition" sortKey="probableCondition" current={sortKey} dir={sortDir} onSort={handleSort} />
                <Th label="Location"  sortKey="locationLabel"    current={sortKey} dir={sortDir} onSort={handleSort} />
                <Th label="Responder" sortKey="responderName"    current={sortKey} dir={sortDir} onSort={handleSort} />
                <Th label="Date"      sortKey="createdAt"        current={sortKey} dir={sortDir} onSort={handleSort} />
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {paginated.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-16 text-center">
                    <div className="text-3xl mb-2">🔍</div>
                    <p className="text-slate-500 font-medium">No cases found</p>
                    <p className="text-slate-400 text-xs mt-1">Try adjusting your filters</p>
                    <button
                      onClick={resetFilters}
                      className="mt-3 text-teal-600 text-sm font-medium hover:underline"
                    >
                      Reset filters
                    </button>
                  </td>
                </tr>
              ) : (
                paginated.map((c: any) => (
                  <tr
                    key={c.id}
                    onClick={() => onViewCase(c.id)}
                    className="hover:bg-teal-50/40 cursor-pointer transition-colors group"
                  >
                    <td className="p-3 font-bold text-slate-700 group-hover:text-teal-700">#{c.id}</td>
                    <td className="p-3">
                      <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${STATUS_BADGE[c.status] || 'bg-slate-100 text-slate-600'}`}>
                        {(c.status || '').replace(/_/g, ' ')}
                      </span>
                    </td>
                    <td className="p-3">
                      <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${SEVERITY_BADGE[c.severity] || 'bg-slate-100 text-slate-600'}`}>
                        {c.severity || '—'}
                      </span>
                    </td>
                    <td className="p-3 text-slate-700 capitalize">{c.species || '—'}</td>
                    <td className="p-3 text-slate-600 max-w-[200px] truncate">{c.probableCondition || '—'}</td>
                    <td className="p-3 text-slate-500 text-xs max-w-[160px] truncate">{c.locationLabel || '—'}</td>
                    <td className="p-3 text-slate-500 text-xs">{c.responderName || <span className="text-slate-300">Unassigned</span>}</td>
                    <td className="p-3 text-slate-400 text-xs whitespace-nowrap">
                      {c.createdAt ? new Date(c.createdAt).toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }) : '—'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        {filtered.length > PAGE_SIZE && (
          <div className="flex items-center justify-between px-4 py-3 border-t border-slate-100 bg-slate-50/50">
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page === 1}
              className="flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-teal-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
            >
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
              </svg>
              Prev
            </button>
            <span className="text-sm text-slate-500">
              Page <span className="font-semibold text-slate-700">{page}</span> of <span className="font-semibold text-slate-700">{totalPages}</span>
            </span>
            <button
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page === totalPages}
              className="flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-teal-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
            >
              Next
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
              </svg>
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
