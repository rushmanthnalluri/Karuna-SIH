import React, { useEffect, useState } from 'react';
import { getMyCases, subscribeToCaseUpdates } from '../api';

interface Props {
  user: any;
}

const STATUS_STEPS = ['reported', 'assigned', 'collected', 'at_clinic', 'in_treatment', 'discharged'];

const getSpeciesEmoji = (species?: string) => {
  const s = (species || '').toLowerCase();
  if (s.includes('dog') || s.includes('pup')) return '🐕';
  if (s.includes('cat') || s.includes('kitten')) return '🐈';
  if (s.includes('cow') || s.includes('calf') || s.includes('cattle')) return '🐄';
  if (s.includes('bird') || s.includes('pigeon') || s.includes('parrot')) return '🐦';
  if (s.includes('monkey')) return '🐒';
  return '🐾';
};

export const CaseList: React.FC<Props> = ({ user }) => {
  const [cases, setCases] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  const load = (showLoading = false) => {
    if (showLoading) setLoading(true);
    getMyCases()
      .then((data) => setCases(Array.isArray(data) ? data : []))
      .catch(() => setCases([]))
      .finally(() => {
        if (showLoading) setLoading(false);
      });
  };

  useEffect(() => {
    load(true);
    return subscribeToCaseUpdates(() => load(false));
  }, []);

  if (loading) {
    return (
      <div className="max-w-4xl mx-auto space-y-4">
        <div className="h-8 w-48 bg-slate-200 rounded-lg animate-pulse" />
        <div className="grid md:grid-cols-2 gap-4">
          {[1, 2, 3, 4].map((n) => (
            <div key={n} className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm space-y-3 animate-pulse">
              <div className="h-5 bg-slate-200 rounded w-1/3" />
              <div className="h-4 bg-slate-200 rounded w-3/4" />
              <div className="h-20 bg-slate-100 rounded-xl" />
            </div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-800">My Reported Cases</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Track real-time treatment and rescue progress for animals you've helped.
          </p>
        </div>
        <span className="text-xs bg-teal-50 text-teal-700 font-semibold px-3 py-1.5 rounded-full border border-teal-200">
          {cases.length} {cases.length === 1 ? 'case' : 'cases'}
        </span>
      </div>

      {cases.length === 0 ? (
        <div className="bg-white rounded-2xl p-12 text-center border border-slate-200 shadow-sm space-y-4">
          <div className="text-5xl">🐾</div>
          <h3 className="text-lg font-bold text-slate-800">No rescue cases yet</h3>
          <p className="text-sm text-slate-500 max-w-sm mx-auto">
            Whenever you report an injured animal, you can track its treatment milestones right here.
          </p>
        </div>
      ) : (
        <div className="grid md:grid-cols-2 gap-4">
          {cases.map((c) => {
            const currentStepIdx = STATUS_STEPS.indexOf(c.status);
            return (
              <div
                key={c.id}
                className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm hover:shadow-md transition-shadow flex flex-col justify-between space-y-4"
              >
                <div>
                  <div className="flex items-start justify-between gap-2 mb-2">
                    <div className="flex items-center gap-2">
                      <span className="text-2xl">{getSpeciesEmoji(c.species)}</span>
                      <div>
                        <span className="text-xs font-bold text-slate-400">CASE #{c.id}</span>
                        <h3 className="font-bold text-slate-800 text-base leading-tight">
                          {c.species ? c.species.toUpperCase() : 'ANIMAL'}
                        </h3>
                      </div>
                    </div>
                    <span
                      className={`text-xs font-bold px-2.5 py-1 rounded-full uppercase tracking-wider ${
                        c.severity === 'critical'
                          ? 'bg-red-100 text-red-700'
                          : c.severity === 'urgent'
                          ? 'bg-orange-100 text-orange-700'
                          : 'bg-emerald-100 text-emerald-700'
                      }`}
                    >
                      {c.severity || 'routine'}
                    </span>
                  </div>

                  {c.imageDataUrl && (
                    <img
                      src={c.imageDataUrl}
                      alt=""
                      className="w-full h-36 object-cover rounded-xl mb-3 bg-slate-100"
                    />
                  )}

                  <p className="text-sm text-slate-700 font-medium mb-1 line-clamp-2">
                    {c.probableCondition || 'Injured animal undergoing evaluation'}
                  </p>
                  <p className="text-xs text-slate-500 flex items-center gap-1">
                    <span>📍</span>
                    <span>{c.locationLabel || 'Location not specified'}</span>
                  </p>
                </div>

                {/* Progress Pipeline Dots */}
                <div className="border-t border-slate-100 pt-3">
                  <div className="flex justify-between items-center text-xs text-slate-500 mb-1.5 font-medium">
                    <span>Status:</span>
                    <span className="text-teal-700 font-bold uppercase">{c.status}</span>
                  </div>
                  <div className="grid grid-cols-6 gap-1">
                    {STATUS_STEPS.map((stepName, idx) => {
                      const isCompleted = currentStepIdx >= idx;
                      const isCurrent = currentStepIdx === idx;
                      return (
                        <div
                          key={stepName}
                          title={stepName}
                          className={`h-2 rounded-full transition-all ${
                            isCurrent
                              ? 'bg-teal-600 ring-2 ring-teal-300'
                              : isCompleted
                              ? 'bg-teal-500'
                              : 'bg-slate-200'
                          }`}
                        />
                      );
                    })}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
