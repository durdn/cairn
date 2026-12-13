import { model, provider } from './web-agent.mjs';

export const name = 'inkling-zap-compaction';
export const inject = ['compaction'];
const selected = target => target.model === model && target.provider === provider;

// The installed DSH pressure meter prices the entire transcript even when the
// runner receives only a suffix. The automatic hook dispatches via this service.
export function useZapMemory(compaction) {
  const original = compaction.compactIfNeeded;
  if (typeof original !== 'function') throw Error('DSH automatic compaction hook unavailable');
  const previous = Object.getOwnPropertyDescriptor(compaction, 'compactIfNeeded');
  async function scoped(agent, trigger, signal) {
    const target = agent.session.requestHeader()?.config;
    if (target && selected(target) && ['pressure', 'context-overflow'].includes(trigger)) return null;
    return original.call(this, agent, trigger, signal);
  }
  compaction.compactIfNeeded = scoped;
  return () => {
    if (compaction.compactIfNeeded !== scoped) return;
    if (previous) Object.defineProperty(compaction, 'compactIfNeeded', previous);
    else delete compaction.compactIfNeeded;
  };
}

export function apply(ctx) {
  ctx.on('dispose', useZapMemory(ctx.compaction));
}
