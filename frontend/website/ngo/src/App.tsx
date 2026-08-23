import React, { useState, useEffect, useCallback } from 'react';
import { LoginPage } from './components/LoginPage';
import { Dashboard } from './components/Dashboard';
import { CaseDetail } from './components/CaseDetail';
import { CaseList } from './components/CaseList';
import { logout as apiLogout } from './api';

type Page = 'login' | 'dashboard' | 'case-detail' | 'cases';

export interface AuthUser {
  token: string;
  refreshToken?: string;
  userId: number;
  name: string;
  email: string;
  role: string;
}

// ─── Breadcrumb helper ──────────────────────────────────────────────────────

function breadcrumb(page: Page, caseId: number | null): React.ReactNode {
  if (page === 'dashboard') return <span className="text-slate-700 font-medium">Dashboard</span>;
  if (page === 'cases') return <span className="text-slate-700 font-medium">Cases</span>;
  if (page === 'case-detail' && caseId)
    return (
      <>
        <span className="text-slate-400">Cases</span>
        <svg className="w-4 h-4 text-slate-300 mx-1" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" /></svg>
        <span className="text-slate-700 font-medium">#{caseId}</span>
      </>
    );
  return null;
}

// ─── Sidebar Nav Button ──────────────────────────────────────────────────────

const SideBtn: React.FC<{ active: boolean; onClick: () => void; icon: React.ReactNode; children: React.ReactNode }> = ({ active, onClick, icon, children }) => (
  <button
    onClick={onClick}
    className={`w-full text-left flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-all duration-150 ${
      active
        ? 'bg-white/15 text-white shadow-sm'
        : 'text-teal-100/80 hover:bg-white/10 hover:text-white'
    }`}
  >
    <span className="text-base">{icon}</span>
    {children}
    {active && <span className="ml-auto w-1.5 h-1.5 rounded-full bg-teal-300" />}
  </button>
);

// ─── App ─────────────────────────────────────────────────────────────────────

export default function App() {
  const [page, setPage] = useState<Page>('dashboard');
  const [user, setUser] = useState<AuthUser | null>(null);
  const [selectedCaseId, setSelectedCaseId] = useState<number | null>(null);

  // Restore session from localStorage
  useEffect(() => {
    const saved = localStorage.getItem('user');
    if (saved) {
      try {
        const u = JSON.parse(saved);
        setUser(u);
      } catch {
        localStorage.removeItem('user');
      }
    }
  }, []);

  // Listen for logout events fired by api.ts on 401 refresh failure
  useEffect(() => {
    const handler = () => doLogout();
    window.addEventListener('karuna:logout', handler);
    return () => window.removeEventListener('karuna:logout', handler);
  }, []);

  const doLogin = useCallback((u: AuthUser) => {
    setUser(u);
    localStorage.setItem('token', u.token);
    if (u.refreshToken) localStorage.setItem('refreshToken', u.refreshToken);
    localStorage.setItem('user', JSON.stringify(u));
    setPage('dashboard');
  }, []);

  const doLogout = useCallback(() => {
    apiLogout();
    setUser(null);
    setPage('login');
  }, []);

  const goToCase = useCallback((id: number) => {
    setSelectedCaseId(id);
    setPage('case-detail');
  }, []);

  if (!user) return <LoginPage onLogin={doLogin} />;

  // ── Initials avatar ──
  const initials = user.name
    .split(' ')
    .map((w) => w[0])
    .join('')
    .toUpperCase()
    .slice(0, 2);

  return (
    <div className="h-screen flex overflow-hidden bg-slate-100">
      {/* ── Fixed Sidebar ─────────────────────────────────── */}
      <aside className="w-60 shrink-0 bg-teal-900 flex flex-col h-full shadow-xl z-20">
        {/* Header */}
        <div className="px-4 py-5 border-b border-teal-800/60">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 bg-white/15 rounded-lg flex items-center justify-center text-base shadow">
              🐾
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="text-white font-bold text-lg tracking-tight font-adlam">Karuṇā</span>
              <span className="text-[10px] font-semibold uppercase tracking-widest bg-teal-600/60 text-teal-200 px-1.5 py-0.5 rounded-md">
                NGO
              </span>
            </div>
          </div>
        </div>

        {/* Nav */}
        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          <p className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-widest text-teal-400/70">
            Operations
          </p>
          <SideBtn active={page === 'dashboard'} onClick={() => setPage('dashboard')} icon="📊">
            Dashboard
          </SideBtn>
          <SideBtn active={page === 'cases'} onClick={() => setPage('cases')} icon="📋">
            All Cases
          </SideBtn>
          <div className="pt-3">
            <p className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-widest text-teal-400/70">
              Links
            </p>
            <a
              href={import.meta.env.VITE_CITIZEN_URL || '/citizen'}
              target="_blank"
              rel="noopener noreferrer"
              className="w-full text-left flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium text-orange-300/90 hover:bg-white/10 hover:text-orange-200 transition-all duration-150"
            >
              <span className="text-base">🏠</span>
              Citizen Portal
              <svg className="ml-auto w-3.5 h-3.5 opacity-50" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
              </svg>
            </a>
          </div>
        </nav>

        {/* Footer */}
        <div className="px-3 py-4 border-t border-teal-800/60">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-full bg-teal-600 text-white text-xs font-bold flex items-center justify-center shrink-0 shadow-inner">
              {initials}
            </div>
            <div className="flex-1 min-w-0">
              <p className="text-white text-sm font-medium truncate">{user.name}</p>
              <p className="text-teal-400 text-xs capitalize">{user.role.toLowerCase()}</p>
            </div>
            <button
              onClick={doLogout}
              title="Sign out"
              className="text-teal-400 hover:text-white transition-colors p-1 rounded-lg hover:bg-white/10"
            >
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1" />
              </svg>
            </button>
          </div>
        </div>
      </aside>

      {/* ── Main area ─────────────────────────────────────── */}
      <div className="flex-1 flex flex-col min-w-0 h-full overflow-hidden">
        {/* Top bar */}
        <header className="shrink-0 h-14 bg-white border-b border-slate-200 flex items-center px-6 gap-4 z-10 shadow-sm">
          {/* Breadcrumb */}
          <nav className="flex items-center text-sm flex-1 min-w-0">
            {breadcrumb(page, selectedCaseId)}
          </nav>

          {/* Right side */}
          <div className="flex items-center gap-3 shrink-0">
            {/* Notification bell */}
            <button className="relative p-1.5 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg transition-colors">
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9" />
              </svg>
              <span className="absolute top-0.5 right-0.5 w-4 h-4 bg-teal-500 text-white text-[9px] font-bold rounded-full flex items-center justify-center leading-none">
                0
              </span>
            </button>

            {/* User chip */}
            <div className="flex items-center gap-2 pl-3 border-l border-slate-200">
              <div className="w-7 h-7 rounded-full bg-teal-700 text-white text-xs font-bold flex items-center justify-center">
                {initials}
              </div>
              <span className="text-sm font-medium text-slate-700">{user.name}</span>
            </div>
          </div>
        </header>

        {/* Page content */}
        <main className="flex-1 overflow-y-auto p-6">
          {page === 'dashboard' && <Dashboard user={user} onViewCase={goToCase} />}
          {page === 'cases' && <CaseList onViewCase={goToCase} />}
          {page === 'case-detail' && selectedCaseId && (
            <CaseDetail
              caseId={selectedCaseId}
              onBack={() => { setSelectedCaseId(null); setPage('cases'); }}
              user={user}
            />
          )}
        </main>
      </div>
    </div>
  );
}
