'use strict';
// The second launch, 86b4c295, stopped at directed.js:22 after the first
// 16-word live fit but before the first output record. TypeError: baseline
// is not a function. Expose the identical private function from study.js.
const {Frontier}=require('../latent_lab/frontier');
const {program}=require('../latent_lab/grow');
const {cpu}=require('./study');
function baseline(rows){
 const q=cpu(),f=new Frontier(6,27);
 f.add(rows);
 const status=f.advance(80000,1),model=f.programs(1)[0];
 return {raw:model?program(model):null,work:f.work,status,us:cpu()-q};
}
require('./study').baseline=baseline;
require('./run_directed');
