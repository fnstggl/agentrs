'use strict';
const {solve}=require('./session'),fs=require('node:fs');
function read(){
 let line='',b=Buffer.alloc(1);
 while(fs.readSync(0,b,0,1,null)){
  if(b[0]===10)return JSON.parse(line);
  line+=String.fromCharCode(b[0]);
 }
 throw Error('end');
}
const send=x=>fs.writeSync(1,JSON.stringify(x)+'\n');
const result=solve(read(),event=>{send({event});return read()},lock=>{send({lock});return read()});
send({result});
