'use strict';
const fs=require('node:fs'),path=require('node:path');
const ctx=require('./portable.js');
const train=require('./composed.json').train;
const {study}=require('./rewire.js')(ctx);
const targets=['overlap','dual','stagger','parity','keep','relabel'];
const root=process.argv[2];
fs.mkdirSync(root);
for(let seed=92210;seed<92218;seed++) {
  const rows=targets.map(kind=>study(seed,kind,train));
  fs.writeFileSync(path.join(root,seed+'.json'),JSON.stringify(rows)+'\n',{flag:'wx'});
  console.log(seed,rows.map(r=>r.arms['16'].live.all));
}
