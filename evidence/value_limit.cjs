'use strict';
const R=require('./value_run.cjs'),A=require('./internal_panel.cjs'),folds=require('./value_folds.json');
for(const f of process.argv.slice(2))for(const h of A.read(f)){
 const w=folds[Math.floor((h.id-9100)/24)],z=[];
 for(const stress of [false,true]){
    const {live,ms}=R.experiment(h,{live:[w]},stress);
    z.push({signals:live.signals,four:live.score[4][0],eight:live.score[8][0],ms});
 }
 console.log(JSON.stringify({id:h.id,z}));
}
