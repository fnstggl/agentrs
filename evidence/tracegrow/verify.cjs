'use strict'
const fs=require('node:fs'),z=require('node:zlib')
const data=z.gunzipSync(fs.readFileSync(process.argv[2])).toString().trim().split(/\s+/).map(r=>r.split(',').map(Number))
const rows=Array.from({length:6},(_,i)=>require('./study'+i+'.json')).flat()
const r=require('./repaired.json')
const verification=rows.map((x,i)=>require('./check').check(data,x,r[i]))
const cert=rows.map((x,i)=>require('./bounds').certify(data,x,r[i],verification[i]))
const equal=require('node:assert/strict').deepEqual
equal(verification,require('./verify.json'))
equal(cert,require('./pairs.json'))
console.log('verified',rows.length,'cases',cert.flatMap(x=>x.pairs).length,'pairs')
