'use strict';
// An optional stopping rule. Only the caller can opt into the closed,
// deterministic minimum-machine assumption. A fixed-tape trial continues.
function certificate(status,leaves,seen,allowStop){
 if(!allowStop||status!=='complete'||leaves.length!==1||leaves[0].edges.includes(-1))return 'continue';
 return seen.size===42?'stop':'cover';
}
module.exports={certificate};
