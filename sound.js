// InfraSound: chiptune effects and tiny looping music for the Project Arena's Arcade mode.
// Web Audio only (no files). The AudioContext is created on the first user click (browser autoplay rules).
// Settings (muted, volume, music on/off) are saved in localStorage.
(function (root) {
    'use strict';
    const KEY = 'infradojo:sound';
    const load = () => { try { return { muted: false, vol: 0.6, music: false, ...JSON.parse(localStorage.getItem(KEY)) }; } catch (e) { return { muted: false, vol: 0.6, music: false }; } };
    const cfg = load();
    const save = () => { try { localStorage.setItem(KEY, JSON.stringify(cfg)); } catch (e) { /* private mode */ } };
    let ctx = null, master = null, sfxBus = null, musicBus = null, noiseBuf = null;

    function unlock() {
        if (!ctx) {
            const AC = root.AudioContext || root.webkitAudioContext;
            if (!AC) return false;
            ctx = new AC();
            master = ctx.createGain(); master.connect(ctx.destination);
            sfxBus = ctx.createGain(); sfxBus.gain.value = 0.5; sfxBus.connect(master);
            musicBus = ctx.createGain(); musicBus.gain.value = 0.22; musicBus.connect(master);
            noiseBuf = ctx.createBuffer(1, ctx.sampleRate * 0.3, ctx.sampleRate);
            const d = noiseBuf.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
            applyVol();
        }
        if (ctx.state === 'suspended') ctx.resume();
        return true;
    }
    const ready = () => ctx && ctx.state === 'running';
    function applyVol() { if (master) master.gain.setTargetAtTime(cfg.muted ? 0 : cfg.vol, ctx.currentTime, 0.02); }

    // one enveloped oscillator note; `to` slides the pitch
    function tone(freq, at, dur, { type = 'square', vol = 0.25, to = 0, bus = sfxBus } = {}) {
        const o = ctx.createOscillator(), g = ctx.createGain();
        o.type = type; o.frequency.setValueAtTime(freq, at);
        if (to) o.frequency.exponentialRampToValueAtTime(to, at + dur);
        g.gain.setValueAtTime(0.0001, at);
        g.gain.exponentialRampToValueAtTime(vol, at + 0.008);
        g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
        o.connect(g); g.connect(bus); o.start(at); o.stop(at + dur + 0.02);
    }
    function noise(at, dur, vol = 0.3, cutoff = 900, bus = sfxBus) {
        const s = ctx.createBufferSource(), f = ctx.createBiquadFilter(), g = ctx.createGain();
        s.buffer = noiseBuf; f.type = 'lowpass'; f.frequency.value = cutoff;
        g.gain.setValueAtTime(vol, at); g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
        s.connect(f); f.connect(g); g.connect(bus); s.start(at); s.stop(at + dur);
    }
    const seq = (notes, step, opts) => { const t = ctx.currentTime; notes.forEach((n, i) => n && tone(n, t + i * step, opts.dur || step * 1.1, opts)); };

    const SFX = {
        click: () => tone(1046, ctx.currentTime, 0.035, { vol: 0.08 }),
        correct: () => seq([659, 880, 1319], 0.07, { type: 'square', vol: 0.18, dur: 0.12 }),
        wrong: () => { const t = ctx.currentTime; tone(180, t, 0.28, { type: 'sawtooth', vol: 0.22, to: 70 }); tone(186, t, 0.28, { type: 'square', vol: 0.1, to: 74 }); },
        stamp: () => { const t = ctx.currentTime; noise(t, 0.09, 0.5, 600); tone(110, t, 0.14, { type: 'sine', vol: 0.5, to: 45 }); },
        beep: () => tone(660, ctx.currentTime, 0.14, { vol: 0.18 }),
        go: () => tone(1319, ctx.currentTime, 0.35, { vol: 0.2 }),
        combo: () => tone(600, ctx.currentTime, 0.16, { vol: 0.16, to: 1400 }),
        fanfare: () => { const t = ctx.currentTime; [523, 659, 784, 1047].forEach((f, i) => tone(f, t + i * 0.12, i === 3 ? 0.6 : 0.13, { vol: 0.2 })); tone(262, t + 0.36, 0.6, { type: 'triangle', vol: 0.3 }); },
        gameover: () => { const t = ctx.currentTime; [523, 466, 392, 330, 262].forEach((f, i) => tone(f, t + i * 0.2, i === 4 ? 0.8 : 0.2, { type: 'triangle', vol: 0.3 })); },
    };
    function play(name) { if (cfg.muted || !ready() || !SFX[name]) return; SFX[name](); }

    // ----- music: a 16-step sequencer, one pattern per level -----
    const SCALE = [0, 3, 5, 7, 10, 12, 15]; // minor pentatonic, two octaves
    const midi = n => 440 * 2 ** ((n - 69) / 12);
    let timer = null, step = 0, nextAt = 0, pattern = null, bpm = 120;
    function makePattern(li) {
        let s = 17 + li * 31; const rnd = () => (s = (s * 9301 + 49297) % 233280) / 233280;
        const roots = [45, 45, 41, 43].map(r => r + (li % 3)); // A-F-G progression, shifted per level
        const lead = Array.from({ length: 16 }, (_, i) => (i % 4 === 0 || rnd() > 0.45) ? 69 + (li % 3) + SCALE[Math.floor(rnd() * SCALE.length)] : 0);
        return { roots, lead };
    }
    function tick() {
        const spb = 60 / bpm / 4; // 16th notes
        while (nextAt < ctx.currentTime + 0.12) {
            const bar = Math.floor(step / 16) % 4, i = step % 16, root_ = pattern.roots[bar];
            if (i % 2 === 0) tone(midi(i % 4 === 0 ? root_ : root_ + 12), nextAt, spb * 1.6, { type: 'triangle', vol: 0.35, bus: musicBus });
            if (pattern.lead[i]) tone(midi(pattern.lead[i]), nextAt, spb * 0.9, { type: 'square', vol: 0.09, bus: musicBus });
            if (i % 4 === 2) noise(nextAt, 0.04, 0.12, 6000, musicBus);
            nextAt += spb; step++;
        }
    }
    function music(on, li = 0, fast = false) {
        stopMusic();
        if (!on || !cfg.music || !ready()) return;
        pattern = makePattern(li); bpm = fast ? 160 : 112 + li * 3; step = 0; nextAt = ctx.currentTime + 0.05;
        timer = setInterval(tick, 40);
    }
    function stopMusic() { if (timer) clearInterval(timer); timer = null; }

    root.InfraSound = {
        unlock, play, music, stopMusic,
        get muted() { return cfg.muted; }, get volume() { return cfg.vol; }, get musicOn() { return cfg.music; },
        setMuted(v) { cfg.muted = !!v; save(); applyVol(); },
        setVolume(v) { cfg.vol = Math.max(0, Math.min(1, +v)); save(); applyVol(); },
        setMusic(v) { cfg.music = !!v; save(); if (!v) stopMusic(); },
        playing: () => !!timer,
    };
})(window);
