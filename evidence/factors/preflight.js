'use strict';
const H=require('./host'),E=require('./extract');
for(let id=1;id<=8;id++){
 const D=[1,2].map(n=>E.discover(H.practice(id,n)));
 const truth=E.canonical(H.primitive(id).map(s=>[...s].map(Number)));
 const bank=E.share(D);
 console.log(JSON.stringify({id,D,truth,bank,hit:bank.includes(truth)}));
}
