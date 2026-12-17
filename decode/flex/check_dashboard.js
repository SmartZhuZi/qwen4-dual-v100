const vm=require('vm'),assert=require('assert'),fs=require('fs');
const js=fs.readFileSync('compare.html','utf8').split('<script>')[1].split('</script>')[0];
const d={};for(const id of ['base','arm','scope','score','legend','groups','order','detail'])d[id]={add(){}};
d.base.value='A';d.scope.value='all';d.order.value='normal';
const ctx={document:{getElementById:id=>d[id],querySelectorAll:()=>[]},Option:class{}};
vm.createContext(ctx);vm.runInContext(js,ctx);
let count=0;
for(const base of ['A','P'])for(const arm of vm.runInContext('keys',ctx))for(const [scope,n] of Object.entries({all:56,graded:54,code:1,zh:1,low:44,high:3,retrieval:3}))for(const order of ['normal','slow','fast']){
 Object.entries({base,arm,scope,order}).forEach(([k,v])=>d[k].value=v);
 vm.runInContext('draw()',ctx);count++;
 assert.equal((d.detail.innerHTML.match(/<tr /g)||[]).length,n);
 assert(!/NaN|undefined|Infinity/.test(d.score.innerHTML+d.detail.innerHTML+d.groups.innerHTML));
}
console.log('dashboard checks passed',count)
