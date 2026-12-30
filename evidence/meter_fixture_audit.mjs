import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';

// Offline check on practice headers and the excluded commissioning fixture.
// Does not read any panel queries or use the Python solver.
function inspectMeter(headers, rows) {
  const range = [0, 1, 2, 3];
  const equal = (x, y) => JSON.stringify(x) === JSON.stringify(y);
  function require(ok) { if (!ok) throw Error("inconsistent archive"); }
  // Canonicalize an effect by the output it produces starting from zero.
  const normal = t => t.map(r => r.map(b => t[0].indexOf(b)));
  const cycles = [];
  for (const a of [1, 2, 3]) for (const b of [1, 2, 3]) {
    if (a === b) continue;
    const p = [0, a, b, 6-a-b];
    const t = range.map(i => range.map(j => p[(4+p.indexOf(j)-p.indexOf(i))%4]));
    if (!cycles.some(v => equal(t,v))) cycles.push(t);
  }
  require(cycles.length === 3 && headers.length === 8 && rows.length === 5);
  const profile = headers.map((r,h) => {
    require(r.history === h);
    const t = r.learned.table;
    require(t.every(v => equal([...v].sort(),range)));
    const fourCycle = cycles.some(c => equal(c,normal(t)));
    const latin = range.every(i => new Set(t.map(x => x[i])).size === 4);
    return {h, ties:r.learned.ties, fourCycle, latin};
  });
  function fit(g,d) {
    const votes = g.map(() => [0,0,0,0]);
    for (const [word,y] of d) {
      let q=0;
      votes[q][y[0]]++;
      for (let i=0;i<word.length;i++) {
        q=g[q][word[i]];
        votes[q][y[i+1]]++;
      }
    }
    return votes.map(r => r.indexOf(Math.max(...r)));
  }
  function compare(g,t,d) {
    const x=fit(g,d), y=fit(t,d), seen=new Set(), pairs=[[0,0,[]]];
    for (const [i,j,w] of pairs) {
      const id=i*t.length+j;
      if (seen.has(id)) continue;
      seen.add(id);
      if (x[i]!==y[j]) return {differentOn:w};
      for (const a of range) pairs.push([g[i][a],t[j][a],[...w,a]]);
    }
    return {equivalent:true,pairs:seen.size};
  }
  const fixture = rows.map(r => {
    const d=r.data, t=r.codes.active;
    require(d.length===32 && r.agent.events.length===8);
    let forecasts=0, misses=0;
    for (const [j,event] of r.agent.events.entries()) {
      const e=event.before, [word,observed]=d[8+j];
      require(equal(word,e.word));
      const predictions=e.models.map(m => {
        let q=0, x=d[0][1][0];
        const out=[x];
        for (const a of word) {
          const [next,effect]=m[q][a];
          q=next;
          x=t[x].indexOf(effect);
          require(x>=0);
          out.push(x);
        }
        return out;
      });
      require(equal(e.predictions,predictions));
      forecasts+=predictions.length;
      const hit=predictions.filter(z => equal(z,observed)).length;
      require(hit===event.survived);
      if (!hit) misses++;
    }
    const results={};
    for (const n of [16,32]) {
      const g=r.graphs;
      results[n]={
        priorVsScratch:compare(g.prior,g.scratch,d.slice(0,n)),
        priorVsLocal:compare(g.prior,g.local,d.slice(0,n)),
        liveVsCold:compare(g.live,g.active,d.slice(0,n)),
        liveVsCut:compare(g.live,g.cut,d.slice(0,n))
      };
      require(compare(g.live,g.restored,d.slice(0,n)).equivalent);
    }
    return {kind:r.kind, forecasts, misses, results};
  });
  return {cycles, profile, fixture};
}

const parse = s => s.trim().split('\n').map(line => JSON.parse(line));
const headers = parse(readFileSync(new URL('meter_aborted.jsonl', import.meta.url),'utf8'));
const encoded = readFileSync(new URL('meter_fixture.gz.b64', import.meta.url),'ascii');
const rows = parse(gunzipSync(Buffer.from(encoded,'base64')).toString('utf8'));
console.log(JSON.stringify(inspectMeter(headers,rows),null,2));
