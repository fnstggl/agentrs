'use strict'
const fs=require('node:fs'),z=require('node:zlib')
const data=z.gunzipSync(fs.readFileSync(process.argv[2])).toString().trim().split(/\s+/).map(r=>r.split(',').map(Number))
const {measure,totals}=require('./panel')
const {audit}=require('./audit')
const v=require('./prior.json')
const rows=[]
for(let i=91100;i<91112;i++)for(const side of [0,1])rows.push(measure(data,v,i,side))
console.log(JSON.stringify({rows,totals:totals(rows),audit:rows.map((r,i)=>audit(data,r,rows[i^1]))}))
