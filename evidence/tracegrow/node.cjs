'use strict'
const fs=require('node:fs'),z=require('node:zlib')
const data=z.gunzipSync(fs.readFileSync(process.argv[2])).toString().trim().split(/\s+/).map(r=>r.split(',').map(Number))
if(data.length!==1797||data.some(a=>a.length!==65||a.some(x=>!Number.isInteger(x))))throw Error('data')
const {train}=require('./run')
const a=train(data,'train')
const b=train(data,'validate',a.v)
console.log(JSON.stringify({train:a.stats,validation:b.stats,model:a.v,training:a.counts,validationRows:b.counts}))
