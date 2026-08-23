import React, { useState, useEffect } from 'react';
import { LoginPage } from './components/LoginPage';
import { RegisterPage } from './components/RegisterPage';
import { LandingPage } from './components/LandingPage';
import { ReportFlow } from './components/ReportFlow';
import { CaseList } from './components/CaseList';
import { DonatePage } from './components/DonatePage';
import { AdoptPage } from './components/AdoptPage';
import { logout as apiLogout } from './api';

type Page = 'login' | 'register' | 'landing' | 'report' | 'my-cases' | 'donate' | 'adopt';

interface AuthUser {
  token: string;
  refreshToken?: string;
  userId: number;
  name: string;
  email: string;
  role: string;
}

export default function App() {
  const [page, setPage] = useState<Page>('landing');
  const [user, setUser] = useState<AuthUser | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    const saved = localStorage.getItem('user');
    if (saved) {
      try {
        setUser(JSON.parse(saved));
      } catch {
        localStorage.removeItem('user');
      }
    }
  }, []);

  const doLogin = (u: AuthUser) => {
    setUser(u);
    localStorage.setItem('token', u.token);
    if (u.refreshToken) localStorage.setItem('refreshToken', u.refreshToken);
    localStorage.setItem('user', JSON.stringify(u));
    setPage('landing');
  };

  const doLogout = async () => {
    await apiLogout();
    setUser(null);
    setPage('landing');
    setMenuOpen(false);
  };

  const navigate = (p: Page) => {
    setPage(p);
    setMenuOpen(false);
  };

  const NAV_ITEMS: { label: string; page: Page; requiresAuth?: boolean }[] = [
    { label: 'Home', page: 'landing' },
    { label: 'Report Animal', page: 'report' },
    { label: 'Donate', page: 'donate' },
    { label: 'Adopt', page: 'adopt' },
    { label: 'My Cases', page: 'my-cases', requiresAuth: true },
  ];

  return (
    <div className="min-h-screen font-sans bg-slate-50 flex flex-col text-slate-800">
      {/* Header */}
      <header className="sticky top-0 z-40 backdrop-blur-md bg-white/90 shadow-sm border-b border-slate-200">
        <div className="container mx-auto px-4 py-3 flex items-center justify-between">
          <button
            onClick={() => navigate('landing')}
            className="flex items-center gap-2 text-2xl font-bold font-adlam text-teal-800 tracking-tight"
          >
            <span>🐾</span>
            <span>Karuṇā</span>
            <span className="text-xs bg-teal-100 text-teal-800 font-sans font-semibold px-2 py-0.5 rounded-full hidden sm:inline-block">
              Citizen
            </span>
          </button>

          {/* Desktop Nav */}
          <nav className="hidden md:flex items-center gap-1 text-sm font-medium">
            {NAV_ITEMS.map((item) => {
              if (item.requiresAuth && !user) return null;
              const active = page === item.page;
              return (
                <button
                  key={item.page}
                  onClick={() => navigate(item.page)}
                  className={`px-3.5 py-2 rounded-xl transition ${
                    active
                      ? 'bg-teal-600 text-white shadow-sm'
                      : 'text-slate-600 hover:text-teal-700 hover:bg-slate-100'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}

            <div className="h-5 w-px bg-slate-200 mx-2" />

            {/* Link to NGO portal */}
            <a
              href={import.meta.env.VITE_NGO_URL || 'http://localhost:5174'}
              target="_blank"
              rel="noopener noreferrer"
              className="px-3.5 py-1.5 rounded-xl text-xs font-semibold text-orange-600 bg-orange-50 border border-orange-200 hover:bg-orange-100 transition"
            >
              NGO Portal ↗
            </a>

            {user ? (
              <div className="flex items-center gap-2 ml-2">
                <span className="text-xs text-slate-500 font-medium hidden lg:inline">
                  {user.name}
                </span>
                <button
                  onClick={doLogout}
                  className="px-3 py-1.5 text-xs text-slate-500 hover:text-red-600 hover:bg-red-50 rounded-lg transition font-medium"
                >
                  Sign Out
                </button>
              </div>
            ) : (
              <button
                onClick={() => navigate('login')}
                className="ml-2 px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-700 text-white font-bold text-xs shadow-md shadow-teal-600/20 transition"
              >
                Sign In
              </button>
            )}
          </nav>

          {/* Mobile Hamburger Button */}
          <button
            onClick={() => setMenuOpen(!menuOpen)}
            className="md:hidden p-2 text-slate-600 hover:text-slate-800 rounded-lg focus:outline-none"
            aria-label="Toggle Navigation Menu"
          >
            <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              {menuOpen ? (
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
              ) : (
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
              )}
            </svg>
          </button>
        </div>

        {/* Mobile Dropdown */}
        {menuOpen && (
          <div className="md:hidden border-t border-slate-200 bg-white px-4 py-3 space-y-1 animate-fade-in shadow-lg">
            {NAV_ITEMS.map((item) => {
              if (item.requiresAuth && !user) return null;
              const active = page === item.page;
              return (
                <button
                  key={item.page}
                  onClick={() => navigate(item.page)}
                  className={`w-full text-left px-3 py-2 rounded-lg text-sm font-medium ${
                    active ? 'bg-teal-600 text-white' : 'text-slate-700 hover:bg-slate-100'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
            <div className="border-t border-slate-100 pt-2 flex flex-col gap-2">
              <a
                href={import.meta.env.VITE_NGO_URL || 'http://localhost:5174'}
                target="_blank"
                rel="noopener noreferrer"
                className="w-full text-center py-2 text-xs font-bold text-orange-600 bg-orange-50 border border-orange-200 rounded-lg"
              >
                Go to NGO Portal ↗
              </a>
              {user ? (
                <button
                  onClick={doLogout}
                  className="w-full text-center py-2 text-xs text-red-600 bg-red-50 rounded-lg font-semibold"
                >
                  Sign Out ({user.name})
                </button>
              ) : (
                <button
                  onClick={() => navigate('login')}
                  className="w-full text-center py-2 text-xs text-white bg-teal-600 rounded-lg font-bold"
                >
                  Sign In
                </button>
              )}
            </div>
          </div>
        )}
      </header>

      {/* Main Page Area */}
      <main className="container mx-auto px-4 py-8 flex-1">
        {page === 'landing' && <LandingPage onNavigate={navigate} user={user} />}
        {page === 'report' && <ReportFlow user={user} onNeedLogin={() => navigate('login')} />}
        {page === 'my-cases' && <CaseList user={user} />}
        {page === 'donate' && <DonatePage />}
        {page === 'adopt' && <AdoptPage />}
        {page === 'login' && <LoginPage onLogin={doLogin} onRegister={() => navigate('register')} />}
        {page === 'register' && <RegisterPage onRegister={doLogin} onBackToLogin={() => navigate('login')} />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-6 text-center text-xs text-slate-500">
        <p className="font-medium">🐾 Karuṇā · AI-Assisted Street Animal Rescue Platform</p>
        <p className="mt-1 text-slate-400">Made with compassion for community welfare in India.</p>
      </footer>
    </div>
  );
}
