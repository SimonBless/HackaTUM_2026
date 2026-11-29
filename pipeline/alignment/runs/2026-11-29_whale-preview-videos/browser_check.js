// Drive the deployed whale page in headless Google Chrome and check video playback, seeking and caption sync.
const { chromium } = require('playwright-core');
const BASE = process.argv[2] || 'http://localhost:8766';
const OUT = process.argv[3] || '.';
(async () => {
  const b = await chromium.launch({executablePath: '/usr/bin/google-chrome', args: ['--headless=new', '--no-sandbox', '--autoplay-policy=no-user-gesture-required']});
  const ctx = await b.newContext({viewport: {width: 1280, height: 1100}, deviceScaleFactor: 1});
  const p = await ctx.newPage();
  const errors = [];
  p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  p.on('pageerror', e => errors.push(String(e)));
  await p.goto(BASE + '/whale', {waitUntil: 'networkidle'});
  await p.waitForSelector('#p-transcript .seg', {timeout: 20000});
  const opts = await p.$$eval('#p-src option', os => os.map(o => ({id: o.value, text: o.textContent})));
  console.log('recordings:', JSON.stringify(opts, null, 0));
  for (const o of opts) {
    await p.selectOption('#p-src', o.id);
    await p.waitForFunction(id => typeof P !== "undefined" && P.src && P.src.id === id && P.segs.length > 0, o.id, {timeout: 20000});
    const info = await p.evaluate(() => ({kind: P.src.kind, video: !!document.querySelector('#p-video'), audio: !!document.querySelector('#p-audio'),
      yt: !!document.querySelector('#yt'), segs: P.segs.length, map: document.querySelector('#p-map').value, vocab: document.querySelector('#p-vocab').value,
      note: document.querySelector('#p-note').textContent.slice(0, 90)}));
    let line = `${o.id}: kind ${info.kind}, video ${info.video}, audio ${info.audio}, youtube ${info.yt}, ${info.segs} segments, map ${info.map}, vocab ${info.vocab}`;
    if (info.video) {
      await p.waitForFunction(() => document.querySelector('#p-video').readyState >= 1, null, {timeout: 20000});
      const dur = await p.evaluate(() => [document.querySelector('#p-video').duration, P.src.duration]);
      // click the middle segment: the video must jump there and the caption must show that word
      const k = Math.floor(info.segs / 2);
      await p.click(`#p-transcript .seg[data-i="${k}"]`);
      await p.waitForFunction(() => !document.querySelector('#p-video').seeking && document.querySelector('#p-video').readyState >= 2, null, {timeout: 20000});
      await p.waitForTimeout(150);
      const s1 = await p.evaluate(k => ({t: document.querySelector('#p-video').currentTime, t0: P.segs[k].t0, want: P.segs[k].word,
        cap: (document.querySelector('#p-cap').firstChild || {}).textContent, now: document.querySelector('#p-top5 .topw .w').firstChild.textContent}), k);
      // play and sample: the caption must always be the word of the segment under the current time
      let bad = 0, n = 0, changes = new Set(), n5 = 0, bad5 = 0, badRaw = 0, tops = new Set();
      await p.evaluate(() => { const v = document.querySelector('#p-video'); v.muted = true; v.currentTime = 0; return v.play(); });
      for (let i = 0; i < 25; i++) {
        await p.waitForTimeout(120);
        const r = await p.evaluate(() => { const t = document.querySelector('#p-video').currentTime; const g = P.segs.find(g => t >= g.t0 && t < g.end);
          const x = P.wins.find(x => t >= x.t0 && t < x.end);
          const rows = [...document.querySelectorAll('#p-top5 .topw .w')].map(e => e.firstChild.textContent);
          const want5 = x ? [0, 1, 2, 3, 4].map(r => P.v.words[P.pred[x.i * P.k + r]]) : [];
          return {t, want: g ? g.word : '', cap: (document.querySelector('#p-cap').firstChild || {}).textContent || '',
                  top: rows.join(','), want5: want5.join(','), n5: rows.length, rank1raw: x ? x.raw : ''}; });
        n++; if (r.want !== r.cap) bad++; changes.add(r.cap);
        n5++; if (r.top !== r.want5 || r.n5 !== (r.want5 ? 5 : 0)) bad5++; if (r.want5 && r.want5.split(',')[0] !== r.rank1raw) badRaw++; tops.add(r.top);
      }
      const tEnd = await p.evaluate(() => { const v = document.querySelector('#p-video'); v.pause(); return v.currentTime; });
      line += ` | duration video ${dur[0].toFixed(2)} vs audio ${dur[1].toFixed(2)} | seek to ${s1.t0.toFixed(2)} -> at ${s1.t.toFixed(2)}, caption "${s1.cap}" want "${s1.want}" top-5 rank 1 "${s1.now}" | playing: ${n - bad}/${n} samples caption = segment under playhead (a mismatch can only be a frame at a boundary), ${changes.size} distinct captions, played to ${tEnd.toFixed(2)} s | top-5 panel = 5 nearest words of the window under the playhead in ${n5 - bad5}/${n5}, rank 1 = that window's raw word ${n5 - badRaw}/${n5}, ${tops.size} distinct top-5 lists`;
      if (o.id === 'HS9OIBifQVw' || o.id === 'g_jijaidSbo' || o.id === 'N144xRl1FOQ') {
        await p.evaluate(k => { const v = document.querySelector('#p-video'); v.currentTime = P.segs[k].t0 + 0.05; }, k);
        await p.waitForFunction(() => !document.querySelector('#p-video').seeking && document.querySelector('#p-video').readyState >= 2, null, {timeout: 20000});
        await p.waitForTimeout(300);
        await p.screenshot({path: `${OUT}/whale_${o.id}.png`, fullPage: false});
      }
    }
    console.log(line);
  }
  console.log('console errors:', errors.length ? errors.join(' | ') : 'none');
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });
