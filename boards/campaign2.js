// Second board campaign: admission probes, wider faults, lossy link, wired link, power.  Uses the functions of campaign.js.  English only.
(() => {
  const M = [0, 1, 2, 3], say = (s) => { NK.log.push(new Date().toISOString().slice(11, 19) + ' ' + s); NK.last = s; };
  const cuts = (s) => NK.plans[s - 2];                                        // commit cuts of the first campaign, per network
  const rep = (n, f) => Array.from({ length: n }, (_, k) => f(k)).flat();
  const guard = async (name, fn) => { if (NK.halt) return; say(name); try { await fn(); say(name + ' done'); } catch (e) { say(name + ' stopped: ' + (e.message || e)); NK.failed = name; } };
  // ---- both boards on USB, supply wire of the sensor open ----
  NK.wireTest = async () => guard('T0 sensor and wire', async () => {
    await NK.open(0); await NK.open(1);
    await NK.runList(0, 'T0 ESP32 sensor', ['INFO', 'INA', 'METER 3000']); await NK.runList(1, 'T0 S3 sensor', ['INFO', 'INA', 'METER 3000']);
    await NK.open(0); await NK.open(1);
    await NK.cmd(1, 'WIRE 921600'); await NK.serve(1);
    await NK.runList(0, 'T0 wire ESP32 to S3', ['WIRE 921600', 'PING', 'PING', 'LINK 4 200', 'LINK 124 200', 'LINK 1024 50']); await NK.unserve(1);
    await NK.open(0); await NK.open(1);
    await NK.cmd(0, 'WIRE 921600'); await NK.serve(0);
    await NK.runList(1, 'T0 wire S3 to ESP32', ['WIRE 921600', 'PING', 'PING', 'LINK 4 200', 'LINK 124 200', 'LINK 1024 50']); await NK.unserve(0);
  });
  // ---- power: board `i` has the USB cable, reads the sensor and supplies the other board, which is measured ----
  // Rounds over all jobs of a phase until every job has `k` good answers.  A command without an answer (the supplied board restarted)
  // stays in the log with its #ERR line; the set-up of the phase is then repeated.
  const good = (r) => r.ok && !r.out.some(s => s.startsWith('#ERR'));
  NK.measure = async (i, name, phases, k = 5, most = 14) => {
    const run = { board: i, name, t0: new Date().toISOString(), items: [], state: 'running', at: '' }; NK.runs.push(run);
    const one = async (c) => {
      run.at = c; const t = performance.now(), r = await NK.cmd(i, c, 40000);
      run.items.push({ c, ok: r.ok, ms: Math.round(performance.now() - t), out: r.out.filter(s => !s.startsWith('#B')) }); return good(r);
    };
    for (const ph of phases) {
      const setup = async () => { for (let t = 0; t < 4; ++t) { let ok = true; for (const c of ph.setup) ok = (await one(c)) && ok; if (ok) return true; await NK.sleep(500); } return false; };
      if (!(await setup())) { run.state = 'set-up failed: ' + ph.setup.join('; '); throw new Error(run.state); }
      const n = ph.jobs.map(() => 0), tries = ph.jobs.map(() => 0);
      for (let round = 0; round < most; ++round) for (let j = 0; j < n.length; ++j) {
        if (NK.halt) { run.state = 'halted'; throw new Error('halted'); }
        if (n[j] >= k) continue; ++tries[j]; if (await one(ph.jobs[j])) ++n[j]; else await setup();
      }
      run.items.push({ c: '# phase ' + ph.name + ' good/tries ' + n.map((x, j) => x + '/' + tries[j]).join(' '), ok: true, ms: 0, out: [] });
    }
    run.state = 'done'; run.t1 = new Date().toISOString(); return run;
  };
  const W = [[45, 230, 60, 160], [66, 220, 48, 130]];                         // inferences per window of about two seconds: ESP32, ESP32-S3
  NK.energyPhases = (i) => {
    const d = 1 - i, n = W[d], c4 = cuts(4), p = [40, 170, 45, 110];
    const pairs = M.flatMap(m => [`EN SEGQ ${m} 0 ${p[m]}`, `EN SEGQ ${m} 0 ${p[m]} ${c4[m].join(' ')}`]);
    return [
      { name: 'one board', setup: ['VTO 6000', 'PING'], jobs: ['EN VIA IDLE 2000', ...M.flatMap(m => [`EN VIA RUNS ${m} 0 ${n[m]} 0`, `EN VIA RUNS ${m} 0 ${n[m]} 3`, `EN VIA TWICE ${m} 0 ${Math.round(n[m] / 2)} 3`])] },
      ...(d === 1 ? [{ name: 'both cores', setup: ['PING', 'VIA DUAL 1'], jobs: M.map(m => `EN VIA RUNS ${m} 0 ${Math.round(n[m] * 1.5)} 0`) }] : []),
      { name: 'pair over the wire', setup: ['PING', 'VIA DUAL 0'], jobs: pairs },
      { name: 'radio on', setup: ['RADIOOFF', 'WIRE 921600', 'PING', `VIA ESPNOW ${NK.mac[i]} 1 3 1448`, `ESPNOW ${NK.mac[d]} 1 3 1448`, 'PING', 'PING'], jobs: ['EN VIA IDLE 2000', ...M.map(m => `EN VIA RUNS ${m} 0 ${n[m]} 3`), ...pairs] },
    ];
  };
  NK.energy = async (i, k = 5) => guard(`E${i} power of the ${i ? 'ESP32' : 'ESP32-S3'}`, async () => {
    const name = `E${i} power of the ${i ? 'ESP32' : 'ESP32-S3'}`; await NK.open(i); await NK.sleep(1500);
    await NK.runList(i, name + ', start', ['INFO', 'WIRE 921600', 'PING', 'PING', 'INA', 'VTO 6000', 'VIA INFO', 'EN VIA IDLE 2000', 'TRACE VIA RUNS 0 0 6 3', `TRACE SEGQ 0 0 8 ${cuts(4)[0].join(' ')}`], 60000);
    await NK.measure(i, name, NK.energyPhases(i), k);
    await NK.runList(i, name + ', end', [`TRACE SEGQ 0 0 8 ${cuts(4)[0].join(' ')}`, 'RADIOOFF', 'VIA RADIOOFF', 'PING', 'EN VIA IDLE 2000'], 60000);
  });
  // ---- campaign D: both boards on USB, kernels of class D on both ----
  NK.campaignD = async (nf = 250) => {
    const c4 = cuts(4), c2 = cuts(2);
    await guard('D1 probes and double execution', async () => {
      await NK.open(0); await NK.open(1);
      const L = ['INFO', ...M.flatMap(m => [`PROBE ${m} 0 5`, `PROBE ${m} 1 2`]), ...M.map(m => `TWICE ${m} 0 ${[40, 100, 40, 100][m]} 3`), ...M.map(m => `RUNS ${m} 0 ${[40, 100, 40, 100][m]} 3`)];
      await Promise.all([NK.runList(0, 'D1 ESP32 probes and double execution', L), NK.runList(1, 'D1 S3 probes and double execution', L)]);
    });
    await guard('D2 faults of seven kinds', async () => { await NK.pair(0, 'D2 faults of seven kinds', [0, 1, 2, 3, 4, 5, 6].flatMap(k => M.map(m => `FSEG ${m} ${nf} ${k} ${1000 * k + m + 1} ${k === 2 ? 256 : 64} ${c4[m].join(' ')}`)), false, 600000); });
    await guard('D3 emulated frame loss', async () => {
      await NK.pair(0, 'D3 emulated frame loss', [0, 50, 100, 200, 300, 400].flatMap(p => [`LOSS ${p}`, 'LINK 64 200', 'LINK 16384 40', ...M.flatMap(m => [`SEG ${m} 0 40 3 0 -1 -1 0 0`, `SEG ${m} 0 40 3 0 -1 -1 0 0 ${c4[m].join(' ')}`]), ...[[0, 0], [1, 0], [2, 4], [3, 0]].map(([m, k]) => `SPLIT ${m} ${k} 0 20`)]).concat(['LOSS 0']), false, 120000);
    });
    await guard('D4 wire between the boards', async () => {
      await NK.open(0); await NK.open(1); await NK.cmd(1, 'WIRE 921600'); if (!(await NK.serve(1))) throw new Error('serve');
      await NK.runList(0, 'D4 wire ESP32 to S3', ['WIRE 921600', 'PING', 'PING', ...[921600, 2000000, 4000000].flatMap(b => [`BAUD ${b}`, 'PING', ...[4, 40, 64, 124, 1024, 4096].map(s => `LINK ${s} 100`), ...M.flatMap(m => [`SEG ${m} 0 40 3 0 -1 -1 0 0`, `SEG ${m} 0 40 3 0 -1 -1 0 0 ${c4[m].join(' ')}`])])], 120000); await NK.unserve(1);
    });
    say('Campaign D finished');
  };
  // ---- campaign E: the probes on kernels of class S ----
  NK.probesS = async (i, tag) => guard(`P ${tag}`, async () => { await NK.open(i); await NK.runList(i, `P ${tag} probes`, ['INFO', ...M.flatMap(m => [`PROBE ${m} 1 1`, `PROBE ${m} 0 1`])], 120000); });
})();
'second campaign loaded';
