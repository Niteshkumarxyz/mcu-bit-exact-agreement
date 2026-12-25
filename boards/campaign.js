// Board campaign, driven from the browser over Web Serial. English only.
(() => {
  const enc = new TextEncoder();
  // ---- event-driven terminal (no polling, so a hidden tab does not slow it down) ----
  NK.hook = (i, re, ms) => new Promise(r => { const t = NK.term[i]; const h = { re, r }; t.hooks.add(h); h.timer = setTimeout(() => { if (t.hooks.delete(h)) r(null); }, ms); });
  NK.open = async (i, reset = true) => {
    if (NK.term[i]) await NK.close(i);
    const p = NK.ports[i]; await p.open({ baudRate: 921600, bufferSize: 262144 });
    await p.setSignals({ dataTerminalReady: false, requestToSend: false });
    const t = { stop: false, wait: new Map(), hooks: new Set(), errs: 0 }; NK.term[i] = t; t.writer = p.writable.getWriter();
    t.on = (s) => {
      for (const h of t.hooks) if (h.re.test(s)) { t.hooks.delete(h); clearTimeout(h.timer); h.r(s); }
      if (s.startsWith('#E ')) { const tag = s.split('~')[0].split(' ')[1]; const f = t.wait.get(tag); if (f) { t.wait.delete(tag); f(true); } }
    };
    t.done = (async () => {
      const dec = new TextDecoder('latin1'); let buf = '';
      while (!t.stop && p.readable) {
        t.reader = p.readable.getReader();
        try { for (;;) { const { value, done } = await t.reader.read(); if (done || t.stop) break; buf += dec.decode(value, { stream: true }); let k; while ((k = buf.indexOf('\n')) >= 0) { const s = buf.slice(0, k).replace(/\r/g, ''); buf = buf.slice(k + 1); NK.lines[i].push(s); t.on(s); } } }
        catch (e) { t.errs++; t.lastErr = String(e); }
        finally { try { t.reader.releaseLock(); } catch (e) {} }
      }
    })();
    return reset ? NK.reset(i) : true;
  };
  NK.reset = async (i) => { const p = NK.ports[i]; const w = NK.hook(i, /#BOOT/, 8000); await p.setSignals({ dataTerminalReady: false, requestToSend: true }); await NK.sleep(120); await p.setSignals({ dataTerminalReady: false, requestToSend: false }); const s = await w; NK.term[i].booted = !!s; NK.bootline = NK.bootline || {}; NK.bootline[i] = s; return !!s; };
  NK.cmd = async (i, text, timeout = 30000) => {
    const tag = 'c' + (NK.tag++), t = NK.term[i], from = NK.lines[i].length;
    const p = new Promise(r => { const timer = setTimeout(() => { if (t.wait.delete(tag)) r(false); }, timeout); t.wait.set(tag, v => { clearTimeout(timer); r(v); }); });
    await t.writer.write(enc.encode(tag + ' ' + text + '\n'));
    const ok = await p; return { ok, out: NK.lines[i].slice(from) };
  };
  NK.serve = async (i) => { const w = NK.hook(i, /^#R serving/, 5000); await NK.term[i].writer.write(enc.encode('sv' + (NK.tag++) + ' SERVE\n')); return !!(await w); };
  NK.unserve = async (i) => { const w = NK.hook(i, /^#E sv/, 8000); await NK.term[i].writer.write(enc.encode('X')); return !!(await w); };
  // ---- one named run: a list of commands on one board ----
  NK.runList = async (i, name, cmds, timeout = 900000) => {
    const run = { board: i, name, t0: new Date().toISOString(), items: [], state: 'running', at: '' }; NK.runs.push(run);
    for (const c of cmds) {
      run.at = c; const t = performance.now(); const r = await NK.cmd(i, c, timeout);
      run.items.push({ c, ok: r.ok, ms: Math.round(performance.now() - t), out: r.out.filter(s => !s.startsWith('#B')) });
      if (!r.ok) { run.state = 'timeout at ' + c; throw new Error(name + ': ' + run.state); }
    }
    run.state = 'done'; run.t1 = new Date().toISOString(); return run;
  };
  const M = [0, 1, 2, 3], OPS = [16, 13, 31, 10], NIN = [200, 400, 40, 248];
  const CUT = [[3072,16384,32768,32768,16384,24576,24576,16384,8192,12288,12288,8192,4096,64,64,10,10],[490,8000,8000,8000,8000,8000,8000,8000,8000,8000,64,64,12,12],[27648,18432,18432,36864,9216,18432,18432,18432,4608,9216,9216,9216,2304,4608,4608,4608,4608,4608,4608,4608,4608,4608,4608,4608,1152,2304,2304,2304,256,256,2,2],[640,128,128,128,128,8,128,128,128,128,640]];
  const OPB = [[16384,16384,16384,16384,8192,8192,8192,8192,4096,4096,4096,4096,64,64,10,10],[8000,8000,8000,8000,8000,8000,8000,8000,8000,64,64,12,12],[18432,18432,36864,9216,18432,18432,18432,4608,9216,9216,9216,2304,4608,4608,4608,4608,4608,4608,4608,4608,4608,4608,4608,1152,2304,2304,2304,256,256,2,2],[128,128,128,128,8,128,128,128,128,640]];
  NK.single = (n = [50, 100, 20, 200], agree = [200, 400, 40, 248], dks = [0, 1, 2, 3]) => ['INFO', ...M.map(m => `AGREE ${m} 0 ${agree[m]}`), ...dks.flatMap(dk => M.map(m => `OPS ${m} 0 ${n[m]} ${dk}`))];
  NK.dual = (n = [50, 100, 20, 200], agree = [200, 400, 40, 248]) => ['DUAL 1', ...M.map(m => `AGREE ${m} 0 ${agree[m]}`), ...M.map(m => `OPS ${m} 0 ${n[m]} 0`), 'DUAL 0'];
  NK.linkCmds = (n = 100) => [3, 2, 1, 0].flatMap(r => [1448, 228].flatMap(f => [`RATE ${r} ${f}`, ...[4, 64, 228, 1024, 1448, 2048, 4096, 8192, 16384, 32768].filter(b => r || b <= 8192).map(b => `LINK ${b} ${r === 0 ? 20 : n}`)])).concat(['RATE 3 1448']);
  NK.splitCmds = (n, models = M) => models.flatMap(m => Array.from({ length: OPS[m] + 1 }, (_, k) => `SPLIT ${m} ${k} 0 ${n}`));
  NK.pipeCmds = (n, models = M) => models.flatMap(m => Array.from({ length: OPS[m] - 1 }, (_, k) => `PIPE ${m} ${k + 1} 0 ${n}`));
  NK.rowCmds = (n = 20) => [0, 1, 2].flatMap(m => [...[20, 35, 50, 65, 80].map(r => `ROWS ${m} 0 ${n} ${r} 0`), ...[20, 50, 80].map(r => `ROWS ${m} 0 ${n} ${r} 1`)]);
  // operator times of a run, in cycles
  NK.opTimes = (run) => { const T = [[], [], [], []]; for (const it of run.items) for (const l of it.out) if (l.startsWith('O ')) { const p = l.split('~')[0].split(' '); if (p[2] === '0') T[+p[1]][+p[3]] = +p[4]; } return T; };
  // commit cuts that minimise the expected re-execution time for one fault at a uniformly random instant
  NK.commits = (t, cut, s) => { const n = t.length, C = [0]; for (const x of t) C.push(C[C.length - 1] + x); let best = null; const rec = (from, left, acc, cost) => { const last = cost + (C[n] - C[from]) ** 2; if (left === 0) { if (!best || last < best.v) best = { v: last, c: acc }; return; } for (let k = from + 1; k < n; ++k) if (cut[k] <= 37880) rec(k, left - 1, [...acc, k], cost + (C[k] - C[from]) ** 2); }; rec(0, s - 1, [], 0); return { cuts: best.c, share: best.v / C[n] ** 2 }; };
  NK.rng = (seed) => { let x = seed >>> 0; return () => { x = (Math.imul(x, 1664525) + 1013904223) >>> 0; return x / 4294967296; }; };
  NK.faultList = (t, m, n, seed) => { const r = NK.rng(seed + 977 * m), tot = t.reduce((a, b) => a + b, 0), L = []; for (let j = 0; j < n; ++j) { let u = r() * tot, k = 0; while (k < t.length - 1 && u >= t[k]) u -= t[k++]; L.push({ m, i: Math.floor(r() * NIN[m]), op: k, byte: Math.floor(r() * OPB[m][k]), mask: 1 << Math.floor(r() * 8), who: r() < 0.5 ? 0 : 1 }); } return L; };
  NK.radio = async (ch, rate, frame) => { const o = []; for (const i of [0, 1]) { const r = await NK.cmd(i, `ESPNOW ${NK.mac[1 - i]} ${ch} ${rate} ${frame}`, 8000); o.push(r.out.join(' | ')); } return o; };
  const both = async (ch = 1) => { if (!(await NK.open(0)) || !(await NK.open(1))) throw new Error('boot'); NK.job.radio = await NK.radio(ch, 3, 1448); if (NK.job.radio.some(s => !s.includes('N 1 '))) throw new Error('radio'); };
  const say = (s) => { NK.log.push(new Date().toISOString().slice(11, 19) + ' ' + s); try { NK.say && NK.say(s); } catch (e) {} };

  NK.faultCmds = (T, n, seed) => {
    const out = { digest1: [], digest4: [], outputs: [], persist: [] }; NK.plan = [];
    for (const m of M) {
      const c4 = NK.commits(T[m], CUT[m], 4); NK.plan.push({ m, cuts: c4.cuts, share: c4.share });
      for (const f of NK.faultList(T[m], m, n, seed)) {
        out.digest1.push(`SEG ${m} ${f.i} 1 3 0 ${f.who} ${f.op} ${f.byte} ${f.mask}`);
        out.digest4.push(`SEG ${m} ${f.i} 1 3 0 ${f.who} ${f.op} ${f.byte} ${f.mask} ${c4.cuts.join(' ')}`);
        out.outputs.push(`FAULT ${m} ${f.i} 3 1 0 ${f.who} ${f.op} ${f.byte} ${f.mask}`);
      }
      for (const f of NK.faultList(T[m], m, Math.ceil(n / 5), seed + 5)) out.persist.push(`SEG ${m} ${f.i} 1 3 2 ${f.who} ${f.op} ${f.byte} ${f.mask} ${c4.cuts.join(' ')}`);
    }
    return out;
  };
  // ---- one run of a board pair: `from` drives, the other board serves; a command that fails is repeated once after a reset ----
  const prepare = async (from, dual, radio = true) => { await both(); if (dual) await NK.cmd(1, 'DUAL 1'); if (!(await NK.serve(1 - from))) throw new Error('serve'); };
  NK.pair = async (from, name, cmds, dual = false, timeout = 60000) => {
    const run = { board: from, name, t0: new Date().toISOString(), items: [], state: 'running', at: '', repeats: 0 }; NK.runs.push(run);
    await prepare(from, dual); const keep = {};
    for (const c of cmds) {
      if (NK.halt) throw new Error('halted');
      run.at = c; const key = c.split(' ')[0]; if (key === 'RATE' || key === 'WHITE') keep[key] = c;
      for (let att = 0; att < 2; ++att) {
        const t = performance.now(), r = await NK.cmd(from, c, timeout), out = r.out.filter(s => !s.startsWith('#B')), ok = r.ok && !out.some(l => l.startsWith('#ERR'));
        run.items.push({ c, ok, ms: Math.round(performance.now() - t), out, att });
        if (ok) break;
        run.repeats++; NK.log.push(new Date().toISOString().slice(11, 19) + ` ${name}: repeat after "${c}" ` + out.slice(0, 2).join(' / '));
        await prepare(from, dual); for (const k of Object.values(keep)) await NK.cmd(from, k, 8000);
      }
    }
    run.state = 'done'; run.t1 = new Date().toISOString(); await NK.unserve(1 - from); return run;
  };
  const phase = async (name, fn) => { if (NK.halt || (NK.only && !NK.only.test(name))) return; say(name); try { await fn(); } catch (e) { say(name + ' stopped: ' + e); } };
  // ---- campaign A: both boards run kernels of the same arithmetic class ----
  NK.campaignA = async (nfault = 400) => {
    await phase('A0 single-board runs, radio off', async () => {
      await NK.open(0); await NK.open(1);
      const [a] = await Promise.all([NK.runList(0, 'A0 ESP32 alone', NK.single()), NK.runList(1, 'A0 S3 alone', [...NK.single(), ...NK.dual()])]);
      NK.T = NK.opTimes(a);
    });
    await phase('A1 radio link', async () => { await NK.pair(0, 'A1 link ESP32 to S3', NK.linkCmds()); await NK.pair(1, 'A1 link S3 to ESP32', NK.linkCmds()); });
    await phase('A1w real tensors with and without whitening', async () => {
      const tens = [3, 1].flatMap(r => [0, 1].flatMap(w => [`RATE ${r} 1448`, `WHITE ${w}`, ...[[0, 1, 200], [0, 2, 100], [0, 5, 100], [0, 8, 200], [1, 1, 200], [1, 5, 200], [2, 1, 40], [2, 3, 40], [2, 6, 40]].map(([m, k, n]) => `TENS ${m} ${k} 0 ${n}`)])).concat(['WHITE 1', 'RATE 3 1448']);
      await NK.pair(0, 'A1w tensors ESP32 to S3', tens); await NK.pair(1, 'A1w tensors S3 to ESP32', tens);
    });
    await phase('A2 split inference at every cut', async () => {
      await NK.pair(0, 'A2 split head ESP32 tail S3', NK.splitCmds(20)); await NK.pair(0, 'A2 split head ESP32 tail S3 dual', NK.splitCmds(20), true);
      await NK.pair(1, 'A2 split head S3 tail ESP32', NK.splitCmds(20)); await NK.pair(1, 'A2 split head S3 dual tail ESP32', NK.splitCmds(20), true);
    });
    await phase('A3 pipelined inference at every cut', async () => {
      await NK.pair(0, 'A3 pipe head ESP32 tail S3', NK.pipeCmds(40)); await NK.pair(0, 'A3 pipe head ESP32 tail S3 dual', NK.pipeCmds(40), true);
      await NK.pair(1, 'A3 pipe head S3 tail ESP32', NK.pipeCmds(40)); await NK.pair(1, 'A3 pipe head S3 dual tail ESP32', NK.pipeCmds(40), true);
    });
    await phase('A3r rows of every convolution shared', async () => { await NK.pair(0, 'A3r rows shared', NK.rowCmds()); });
    const T = NK.T, plan = [2, 3, 4].map(s => M.map(m => NK.commits(T[m], CUT[m], s).cuts)); NK.plans = plan;
    await phase('A4 replicated inference without faults', async () => {
      await NK.pair(0, 'A4 replicated no faults', M.flatMap(m => [`REPL ${m} 0 50 0 1 0 0`, `REPL ${m} 0 50 1 0 0 0`, `REPL ${m} 0 50 2 0 0 0`, `REPL ${m} 0 50 3 0 0 0`, `SEG ${m} 0 50 3 0 -1 -1 0 0`, ...plan.map(p => `SEG ${m} 0 50 3 0 -1 -1 0 0 ${p[m].join(' ')}`)]));
    });
    const F = NK.faultCmds(T, nfault, 20261225);
    await phase('A5 injected faults', async () => {
      await NK.pair(0, 'A5 faults outputs compared', F.outputs); await NK.pair(0, 'A5 faults digests 1 segment', F.digest1);
      await NK.pair(0, 'A5 faults digests 4 segments', F.digest4); await NK.pair(0, 'A5 persistent faults digests 4 segments', F.persist);
    });
    await phase('A6 long fault-free run', async () => { await NK.pair(0, 'A6 soak', ['REPL 1 0 10000 3 0 0 1', 'REPL 0 0 3000 3 0 0 1', 'REPL 2 0 3000 3 0 0 1', 'REPL 3 0 6000 3 0 0 1'], false, 900000); });
    say('Campaign A finished');
  };
  // ---- campaign B: the ESP32 keeps its kernels, the S3 runs another arithmetic class ----
  NK.campaignB = async (tag, nsplit = 10, small = false) => {
    await phase(`B0 S3 alone, ${tag}`, async () => { await NK.open(1); await NK.runList(1, `B0 ${tag} alone`, small ? NK.single([5, 10, 3, 50], [200, 400, 40, 248], [0]) : NK.single()); });
    await phase(`B1 replicated, S3 ${tag}`, async () => {
      await NK.pair(0, `B1 replicated outputs compared S3 ${tag}`, M.map(m => `REPL ${m} 0 ${NIN[m]} 0 1 0 1`), false, 600000);
      await NK.pair(0, `B1 replicated digests S3 ${tag}`, M.map(m => `REPL ${m} 0 ${NIN[m]} 3 0 0 1`), false, 600000);
    });
    await phase(`B1r rows shared, S3 ${tag}`, async () => { await NK.pair(0, `B1r rows shared S3 ${tag}`, [0, 1, 2].flatMap(m => [`ROWS ${m} 0 20 50 1`, `REPL ${m} 0 10 3 0 0 0`]), false, 120000); });
    await phase(`B2 split, S3 ${tag}`, async () => { await NK.pair(0, `B2 split head ESP32 tail S3 ${tag}`, NK.splitCmds(nsplit), false, 120000); await NK.pair(1, `B2 split head S3 tail ESP32 ${tag}`, NK.splitCmds(nsplit), false, 120000); });
    say('Campaign B finished, S3 = ' + tag);
  };
  // ---- campaign C: like B, with shorter lists, for the slow reference kernels (5.3 s per image on the S3).  The last SPLIT commands are
  //      the stored inputs whose label changes at that cut according to the host (results of host/h03).  The serving board waits at most
  //      3 s for a tensor, so image 83, whose label changes only after cut 6 with the S3 first, is left out. ----
  NK.campaignC = async (tag) => {
    const N = [20, 40, 20, 100], cuts = [[1, 2, 3, 5], [1, 2, 4, 6, 8], [1, 4, 8, 13, 20], [1, 3, 5, 7, 9]], gen = cuts.flatMap((c, m) => c.map(k => `SPLIT ${m} ${k} 0 10`));
    const one = L => L.map(([m, k, i]) => `SPLIT ${m} ${k} ${i} 1`);
    const ds = [[0, 1, 0], [0, 1, 16], [0, 1, 30], [0, 1, 82], [0, 1, 118], [0, 1, 155], [1, 2, 58], [1, 1, 114]], sd = [[0, 1, 2], [0, 2, 17], [0, 2, 115], [0, 1, 145], [0, 1, 161], [1, 2, 61], [1, 2, 321], [1, 2, 353]];
    await phase(`B0 S3 alone, ${tag}`, async () => { await NK.open(1); await NK.runList(1, `B0 ${tag} alone`, NK.single([2, 3, 2, 10], [40, 100, 40, 248], [0])); });
    await phase(`B2 split, S3 ${tag}`, async () => { await NK.pair(0, `B2 split head ESP32 tail S3 ${tag}`, gen.concat(one(ds)), false, 180000); await NK.pair(1, `B2 split head S3 tail ESP32 ${tag}`, gen.concat(one(sd)), false, 180000); });
    await phase(`B1r rows shared, S3 ${tag}`, async () => { await NK.pair(0, `B1r rows shared S3 ${tag}`, [0, 1, 2].map(m => `ROWS ${m} 0 10 50 1`), false, 180000); });
    await phase(`B1 replicated, S3 ${tag}`, async () => { await NK.pair(0, `B1 replicated digests S3 ${tag}`, M.map(m => `REPL ${m} 0 ${N[m]} 3 0 0 0`), false, 600000); await NK.pair(0, `B1 replicated outputs compared S3 ${tag}`, M.map(m => `REPL ${m} 0 ${N[m]} 0 1 0 0`), false, 600000); });
    say('Campaign C finished, S3 = ' + tag);
  };
  // one board alone with the images s_ref, e_ref and e_refs
  NK.aloneShort = async (i, tag) => { await NK.open(i); await NK.runList(i, `B0 ${tag} alone`, NK.single([1, 2, 1, 5], [20, 40, 20, 100], [0])); };
  // ---- export: a line with a good CRC loses the CRC (it is computed again when unpacked), a trace equal to its class is named, not listed ----
  NK.shortText = (runs) => { const o = []; for (const r of runs) { o.push(`@RUN|${r.name}|${r.board}|${r.t0}|${r.t1 || ''}|${r.state}|${r.repeats || 0}`); for (const it of r.items) { o.push(`@CMD|${it.c}|${it.ms}|${it.ok ? 1 : 0}|${it.att || 0}`); for (const l of it.out) {
    if (!NK.good(l)) { o.push('!' + l); continue; }
    const b = l.slice(0, l.lastIndexOf('~'));
    if (b.startsWith('A ')) { const p = b.split(' '), m = +p[1], i = +p[2], e = NK.exp[m], d = p.slice(5); const eq = (E) => d.length === e.k && d.every((x, k) => parseInt(x, 16) === E[i * e.k + k]); if (eq(e.D)) { o.push(`a ${m} ${i} ${p[3]} ${p[4]} D`); continue; } if (eq(e.S)) { o.push(`a ${m} ${i} ${p[3]} ${p[4]} S`); continue; } }
    o.push(b); } } } return o.join('\n'); };
  NK.gz = async (text) => { const cs = new CompressionStream('gzip'), w = cs.writable.getWriter(); w.write(enc.encode(text)); w.close(); return new Uint8Array(await new Response(cs.readable).arrayBuffer()); };
  NK.b64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode(...u8.subarray(i, i + 0x8000)); return btoa(s).replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', ''); };
  NK.sha = async (u8) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', u8))].slice(0, 8).map(b => b.toString(16).padStart(2, '0')).join('');
  NK.pack = async (runs) => { const text = NK.shortText(runs), z = await NK.gz(text), b = NK.b64(z), rows = []; for (let i = 0; i < b.length; i += 912) rows.push(b.slice(i, i + 912).replace(/(.{16})/g, '$1 ').trim()); NK.P = { rows, chars: text.length, gz: z.length, sha: (await NK.sha(enc.encode(text))).match(/.{4}/g).join(' ') }; return { chars: text.length, gz: z.length, rows: rows.length, parts: Math.ceil(rows.length / 52), sha: NK.P.sha }; };
  NK.part = (k) => { const r = NK.P.rows.slice(k * 52, k * 52 + 52); while (r.length < 52) r.push('.'.repeat(960)); return r; };
  NK.status = () => ({ log: NK.log.slice(-4), runs: NK.runs.slice(-3).map(r => `${r.name}: ${r.state} ${r.items.length} ${r.at} repeats=${r.repeats || 0}`) });
})();
'campaign code loaded';
