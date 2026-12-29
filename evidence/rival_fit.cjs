'use strict';
const fs=require('node:fs'),R=require('./rivals.cjs');
const data=fs.readFileSync(process.argv[2],'utf8').trim().split('\n').flatMap(JSON.parse);
if(data.length!==256||data.some((v,k)=>v.i!==106000+(k>>1)||v.j!==k%2))throw Error('practice set');
console.log(JSON.stringify(R.policies(data),null,2));