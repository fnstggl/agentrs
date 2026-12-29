'use strict';
const fs=require('node:fs'),D=require('./decide.cjs');
const H=fs.readFileSync(process.argv[2],'utf8').trim().split('\n').map(JSON.parse);
if(H.length!==96||H.some((h,i)=>h.id!==100+i||h.out.length!==20))throw Error('practice');
const data=H.flatMap(h=>h.out);
console.log(JSON.stringify({full:D.fit(data),early:D.fit(data.slice(0,320)),cross:D.fit(data,710)},null,2));