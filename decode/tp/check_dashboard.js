const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('compare.html','utf8');
const script=html.split('<script>')[1].split('</script>')[0];
const d={};for(const k of ['ref','alt','scope','sort','score','legend','chart','data'])d[k]={add(){}};
d.ref.value="A";d.scope.value="all";d.sort.value="default";
const ctx={document:{getElementById:id=>d[id],querySelectorAll:()=>[]},Option:class{}};
vm.createContext(ctx);vm.runInContext(script,ctx);
assert(d.score.innerHTML.includes('56 / 56'));d.alt.value='X';vm.runInContext('draw()',ctx);assert(d.score.innerHTML.includes('50.645'));
for(let ref of ['A','C'])for(let scope of ['all','graded','long'])for(let alt of vm.runInContext('keys',ctx)) for(let sort of ['default','plus','minus']){
 d.ref.value=ref;d.scope.value=scope;d.alt.value=alt;d.sort.value=sort;vm.runInContext('draw()',ctx);
 assert(!/undefined|NaN/.test(d.score.innerHTML+d.chart.innerHTML+d.data.innerHTML));
 assert.equal((d.data.innerHTML.match(/<tr>/g)||[]).length,{all:56,graded:54,long:2}[scope]);
}
console.log('OK',vm.runInContext('keys.length',ctx)*18,'combinations');
