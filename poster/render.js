const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1588, height: 2245 } });
  await p.goto('file://' + process.argv[2], { waitUntil: 'networkidle' });
  await p.evaluate(() => document.fonts.ready);
  const over = await p.evaluate(() => {
    const pg = document.querySelector('.page'); const r = [];
    r.push(['page', pg.scrollHeight, pg.clientHeight]);
    document.querySelectorAll('.box').forEach((b,i)=>{ if (b.scrollHeight > b.clientHeight+1) r.push(['box'+i, b.scrollHeight, b.clientHeight]); });
    const last = pg.lastElementChild.getBoundingClientRect();
    r.push(['last-bottom', last.bottom, pg.getBoundingClientRect().bottom]);
    return r;
  });
  console.log(JSON.stringify(over));
  await p.pdf({ path: process.argv[3], width: '420mm', height: '594mm', printBackground: true, preferCSSPageSize: true });
  await b.close();
})();
