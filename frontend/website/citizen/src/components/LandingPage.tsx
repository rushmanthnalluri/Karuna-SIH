import React, { useEffect, useState } from 'react';
import { getCases, getOpenCases } from '../api';

type Page = 'login' | 'register' | 'landing' | 'report' | 'my-cases' | 'donate' | 'adopt';

interface Props {
  onNavigate: (p: Page) => void;
  user: any;
}

export const LandingPage: React.FC<Props> = ({ onNavigate, user }) => {
  const [allCases, setAllCases] = useState<any[]>([]);
  const [openCases, setOpenCases] = useState<any[]>([]);

  useEffect(() => {
    getCases()
      .then((res) => setAllCases(Array.isArray(res) ? res : []))
      .catch(() => {});
    getOpenCases()
      .then((res) => setOpenCases(Array.isArray(res) ? res : []))
      .catch(() => {});
  }, []);

  return (
    <div className="space-y-12 pb-12">
      {/* Hero Section */}
      <section className="bg-gradient-to-br from-teal-800 via-teal-700 to-emerald-700 text-white rounded-3xl p-8 md:p-14 text-center shadow-xl relative overflow-hidden">
        <div className="relative z-10 max-w-3xl mx-auto space-y-4">
          <div className="text-5xl md:text-6xl animate-bounce">🐾</div>
          <h1 className="text-4xl md:text-6xl font-bold tracking-tight font-adlam">Karuṇā</h1>
          <p className="text-xl md:text-2xl text-teal-100 font-medium">
            AI-Assisted Community Street Animal Rescue
          </p>
          <p className="text-teal-200 max-w-xl mx-auto text-sm md:text-base leading-relaxed">
            Found an animal in distress? Upload a photo and location to get instant AI-guided first-aid instructions
            while our network alerts nearby volunteer responders.
          </p>

          {user && (
            <div className="inline-flex items-center gap-2 bg-white/20 border border-white/30 px-4 py-1.5 rounded-full text-xs md:text-sm text-white backdrop-blur-sm">
              <span>👋</span>
              <span>
                Welcome back, <strong>{user.name}</strong>
              </span>
            </div>
          )}

          <div className="pt-4 flex flex-wrap justify-center gap-3">
            <button
              onClick={() => onNavigate('report')}
              className="bg-white text-teal-800 font-bold px-7 py-3.5 rounded-xl shadow-lg hover:scale-105 transition-all text-sm md:text-base"
            >
              Report an Animal →
            </button>
            <button
              onClick={() => onNavigate('donate')}
              className="bg-transparent text-white font-bold px-7 py-3.5 rounded-xl border-2 border-white/60 hover:bg-white/10 transition-all text-sm md:text-base"
            >
              Donate to a Case
            </button>
            {!user && (
              <button
                onClick={() => onNavigate('login')}
                className="bg-white/15 text-white font-medium px-6 py-3.5 rounded-xl border border-white/20 hover:bg-white/25 transition-all text-sm md:text-base"
              >
                Sign In
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Live Stats Row */}
      <section className="grid sm:grid-cols-3 gap-4">
        <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm text-center">
          <div className="text-3xl mb-1">📋</div>
          <div className="text-3xl font-extrabold text-slate-800">
            {allCases.length > 0 ? allCases.length : '120+'}
          </div>
          <div className="text-xs text-slate-500 font-semibold uppercase tracking-wider mt-1">
            Total Rescues Tracked
          </div>
        </div>

        <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm text-center">
          <div className="text-3xl mb-1">🚨</div>
          <div className="text-3xl font-extrabold text-teal-700">
            {openCases.length > 0 ? openCases.length : '8'}
          </div>
          <div className="text-xs text-slate-500 font-semibold uppercase tracking-wider mt-1">
            Active Rescue Operations
          </div>
        </div>

        <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm text-center">
          <div className="text-3xl mb-1">💚</div>
          <div className="text-3xl font-extrabold text-emerald-700">100% Free</div>
          <div className="text-xs text-slate-500 font-semibold uppercase tracking-wider mt-1">
            Open Access for Citizens & Rescuers
          </div>
        </div>
      </section>

      {/* How It Works */}
      <section className="space-y-6">
        <div className="text-center">
          <h2 className="text-2xl md:text-3xl font-bold text-slate-800">How Karuṇā Works</h2>
          <p className="text-sm text-slate-500 mt-1">Seamless end-to-end support from report to recovery.</p>
        </div>

        <div className="grid sm:grid-cols-2 md:grid-cols-4 gap-6">
          {[
            {
              step: '1',
              icon: '📸',
              title: 'Photo & Location',
              desc: 'Upload a picture of the animal in distress with your GPS/landmark location.',
            },
            {
              step: '2',
              icon: '🤖',
              title: 'AI Medical Triage',
              desc: 'Vision AI analyzes severity, estimates medical costs, and provides first-aid steps.',
            },
            {
              step: '3',
              icon: '🚑',
              title: 'NGO Dispatch',
              desc: 'Local partner NGOs and verified volunteers receive immediate alert notifications.',
            },
            {
              step: '4',
              icon: '🏡',
              title: 'Track to Adoption',
              desc: 'Follow recovery milestones, sponsor medical treatments, or adopt healed animals.',
            },
          ].map((item) => (
            <div
              key={item.step}
              className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm relative space-y-3"
            >
              <span className="absolute top-4 right-4 w-6 h-6 rounded-full bg-teal-50 text-teal-700 text-xs font-bold flex items-center justify-center">
                {item.step}
              </span>
              <div className="text-3xl">{item.icon}</div>
              <h3 className="font-bold text-slate-800 text-base">{item.title}</h3>
              <p className="text-xs text-slate-500 leading-relaxed">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Trust & Community Badges */}
      <section className="bg-slate-100 rounded-3xl p-8 border border-slate-200">
        <div className="grid md:grid-cols-3 gap-6 text-center">
          <div className="space-y-1">
            <span className="text-2xl">🧠</span>
            <h4 className="font-bold text-slate-800 text-sm">Gemini AI Vision</h4>
            <p className="text-xs text-slate-500">Instant wound and condition severity triage</p>
          </div>
          <div className="space-y-1">
            <span className="text-2xl">🤝</span>
            <h4 className="font-bold text-slate-800 text-sm">Realtime Coordination</h4>
            <p className="text-xs text-slate-500">Live WebSocket updates between citizens and responders</p>
          </div>
          <div className="space-y-1">
            <span className="text-2xl">📜</span>
            <h4 className="font-bold text-slate-800 text-sm">Verified Recognition</h4>
            <p className="text-xs text-slate-500">Appreciation certificates for citizen reporters</p>
          </div>
        </div>
      </section>
    </div>
  );
};
