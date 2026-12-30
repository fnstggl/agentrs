'use strict'
const fs=require('node:fs'),z=require('node:zlib')
const data=z.gunzipSync(fs.readFileSync(process.argv[2])).toString().trim().split(/\s+/).map(r=>r.split(',').map(Number))
const {trainEdges}=require('./regions')
const {second}=require('./repair')
const rows=Array.from({length:6},(_,i)=>require('./study'+i+'.json')).flat()
const trained=trainEdges(data)
const results=rows.map(row=>second(data,row,trained.v))
console.log(JSON.stringify({trained,results}))
