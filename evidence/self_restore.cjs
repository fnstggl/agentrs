'use strict';
// In a clean copy, reconstruct exactly the frozen pupils. With a training
// run on the command line, also require equality to all archived weights.
const fs=require('node:fs'),assert=require('node:assert/strict');
const w={...require('./self_editors.json'),pupils:[...require('./self_pack0.json'),...require('./self_pack1.json')]};
if(process.argv[2])assert.deepEqual(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),w);
console.log(JSON.stringify(w));
