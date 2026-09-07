/* Designed sonification, not decoded sound, binaural therapy or a memory claim. */
export interface Atom {family?: string; signal: number}
export interface Note {frequency: number; gain: number; at: number; duration: number; harmonic: number}
const FAMILIES = ['matter', 'life', 'people', 'place', 'time', 'quantity', 'thought', 'action'];
const STEPS = [0, 2, 4, 7, 9, 12, 14, 16];
export function createScore(atoms: Atom[]): Note[] {
  return atoms.slice(0, 24).map((atom, index) => {
    if (!Number.isFinite(atom.signal)) throw new Error('Nonfinite sensory feature');
    const normalized = (Math.tanh(atom.signal) + 1) / 2;
    const family = FAMILIES.indexOf(atom.family ?? '');
    const pitch = family < 0 ? Math.min(7, Math.floor(normalized * 8)) : family;
    return {frequency: 130.8128 * 2 ** (STEPS[pitch]! / 12), gain: .065 + normalized * .025,
      at: index * 1.25, duration: .8 + normalized * .25, harmonic: .08 + normalized * .1};
  });
}

/** Shared by live playback and OfflineAudioContext signal verification. */
export function scheduleScore(context: BaseAudioContext, notes: Note[], destination: AudioNode, offset = context.currentTime + .04): OscillatorNode[] {
  const voices: OscillatorNode[] = [];
  for (const note of notes) {
    for (const harmonic of [1, 2]) {
      const voice = context.createOscillator();
      const envelope = context.createGain();
      const start = offset + note.at;
      voice.type = 'sine';
      voice.frequency.value = note.frequency * harmonic;
      envelope.gain.setValueAtTime(0, start);
      envelope.gain.linearRampToValueAtTime(note.gain * (harmonic === 1 ? 1 : note.harmonic), start + .07);
      envelope.gain.exponentialRampToValueAtTime(.0001, start + note.duration);
      envelope.gain.linearRampToValueAtTime(0, start + note.duration + .04);
      voice.connect(envelope).connect(destination);
      voice.start(start);
      voice.stop(start + note.duration + .05);
      voice.onended = () => {voice.disconnect(); envelope.disconnect();};
      voices.push(voice);
    }
  }
  return voices;
}

export function mountSensory(reader: HTMLElement, controls: HTMLElement) {
  const motion = controls.querySelector<HTMLButtonElement>('[data-motion]')!;
  const sound = controls.querySelector<HTMLButtonElement>('[data-sound]')!;
  const volume = controls.querySelector<HTMLInputElement>('[data-volume]')!;
  const status = controls.querySelector<HTMLElement>('[data-sensory-status]')!;
  const preference = typeof globalThis.matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : undefined;
  let atoms: Atom[] = [], animations: Animation[] = [], context: AudioContext | undefined;
  let voices: OscillatorNode[] = [], master: GainNode | undefined, timer: ReturnType<typeof setTimeout> | undefined;
  let generation = 0, motionOn = false;
  const stopSound = () => {
    generation++;
    clearTimeout(timer);
    if (context && master) {master.gain.cancelScheduledValues(context.currentTime); master.gain.setTargetAtTime(0, context.currentTime, .015);}
    for (const v of voices) {try {v.stop();} catch { /* already ended */ }}
    voices = [];
    void context?.suspend();
    sound.textContent = 'Play sound'; sound.setAttribute('aria-pressed', 'false');
    controls.dataset.audioState = 'stopped';
  };
  const stopMotion = () => {
    for (const animation of animations) animation.cancel();
    animations = []; motionOn = false;
    motion.textContent = 'Text motion: off'; motion.setAttribute('aria-pressed', 'false');
  };
  const stop = () => {stopSound(); stopMotion();};
  motion.addEventListener('click', () => {
    if (motionOn) return stopMotion();
    if (!preference || preference.matches) {status.textContent = 'Motion is unavailable or reduced on this device.'; return;}
    const spans = reader.querySelectorAll<HTMLElement>('[data-neural-span], [data-concept-id]');
    if (!spans.length) {status.textContent = 'Transform text first.'; return;}
    animations = Array.from(spans).map((span, i) => {
      const strength = (Math.tanh(atoms[Math.min(i, atoms.length - 1)]?.signal ?? 0) + 1) / 2;
      return span.animate([{translate:'0 0', opacity:1}, {translate:`0 ${-.5 - strength}px`, opacity:.88}, {translate:'0 0', opacity:1}],
        {duration: 5000 + strength * 3500, delay: -(i % 6) * 500, iterations: Infinity, easing:'ease-in-out'});
    });
    motionOn = true; motion.textContent = 'Text motion: on'; motion.setAttribute('aria-pressed', 'true');
    status.textContent = 'Slow typographic breathing. No flashes or reading-speed changes.';
  });
  sound.addEventListener('click', () => {
    if (sound.getAttribute('aria-pressed') === 'true') {stopSound(); return;}
    if (!atoms.length) {status.textContent = 'Transform text first.'; return;}
    const serial = ++generation;
    try {
      context ??= new AudioContext(); // Created ONLY inside an explicit click.
      if (!master) {
        master = context.createGain();
        const compressor = context.createDynamicsCompressor();
        compressor.threshold.value = -24; compressor.ratio.value = 6;
        master.connect(compressor).connect(context.destination);
      }
      sound.setAttribute('aria-pressed', 'true'); sound.textContent = 'Stop sound';
      void context.resume().then(() => {
        if (serial !== generation || document.hidden) return;
        master!.gain.setValueAtTime(.08 * Number(volume.value), context!.currentTime);
        const score = createScore(atoms);
        voices = scheduleScore(context!, score, master!);
        controls.dataset.audioState = 'playing';
        status.textContent = 'Quiet tonal cues, not narration. Keep your device volume low. No memory benefit is established.';
        timer = setTimeout(stopSound, ((score.at(-1)?.at ?? 0) + 1.5) * 1000);
      }).catch(() => {stopSound(); status.textContent = 'Audio could not start. Check browser audio permissions.';});
    } catch {stopSound(); status.textContent = 'Web Audio is unavailable in this browser.';}
  });
  volume.addEventListener('input', () => {
    if (master && context) master.gain.setTargetAtTime(.08 * Number(volume.value), context.currentTime, .02);
  });
  preference?.addEventListener('change', () => {if (preference.matches) stopMotion();});
  document.addEventListener('visibilitychange', () => {if (document.hidden) stop();});
  window.addEventListener('pagehide', stop);
  return {stop, setAtoms(next: Atom[]) {stop(); atoms = next; controls.hidden = next.length === 0;},
    destroy() {stop(); void context?.close();}};
}
