// Execute production launcher.js helpers for LayerwiseSampleThinking in a
// model-free DOM harness. No browser, GPU, HTTP service or synthetic copy.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'monitor/launcher.js'),'utf8');

function production(name){
  const start=source.indexOf(`  function ${name}(`);
  assert.ok(start>=0,`missing production helper ${name}`);
  const lineEnd=source.indexOf('\n',start);
  if(source.slice(start,lineEnd).trimEnd().endsWith('}'))return source.slice(start,lineEnd);
  const end=source.indexOf('\n  }',start);
  assert.ok(end>start,`missing helper end ${name}`);
  return source.slice(start,end+4);
}

const resourceLine=source.split('\n').find(line=>line.includes('const layerwiseResources='));
const makeSelect=(param,value='',opts=[['','Worker default'],['true','On'],['false','Off']])=>({
  value,type:'select-one',disabled:false,
  dataset:{param,booleanSelect:'true'},
  options:opts.map(([v,t])=>({value:v,textContent:t})),
  validity:'',
  setCustomValidity(msg){this.validity=msg;},
  closest(){return {hidden:false};}
});
const inputs={
  Backend:{value:'ninfer',type:'text',disabled:false,dataset:{param:'Backend'}},
  Worker:{value:'worker-new',type:'text',disabled:false,dataset:{param:'Worker'}},
  RecallStrategy:{value:'layerwise',type:'text',disabled:false,dataset:{param:'RecallStrategy'}},
  LayerwiseSampleThinking:makeSelect('LayerwiseSampleThinking','')
};
const context={
  console,
  tr:(zh,en)=>en,
  root:{
    querySelector(sel){const m=sel.match(/^\[data-param=([^\]]+)\]$/);return m?inputs[m[1]]||null:null;},
    querySelectorAll(){return Object.values(inputs);}
  }
};
vm.createContext(context);
vm.runInContext(
  resourceLine+'\n'+['resourceOverride','captureDraft','collect'].map(production).join('\n'),
  context
);

// 1. Omitted ('') stays omitted in both captureDraft and collect (never becomes false).
assert.equal(context.captureDraft().parameters.LayerwiseSampleThinking,undefined);
assert.equal(context.collect().parameters.LayerwiseSampleThinking,undefined);

// 2. Explicit 'true' and 'false' serialize as booleans in both captureDraft and collect.
inputs.LayerwiseSampleThinking.value='false';
assert.strictEqual(context.captureDraft().parameters.LayerwiseSampleThinking,false);
assert.strictEqual(context.collect().parameters.LayerwiseSampleThinking,false);

inputs.LayerwiseSampleThinking.value='true';
assert.strictEqual(context.captureDraft().parameters.LayerwiseSampleThinking,true);
assert.strictEqual(context.collect().parameters.LayerwiseSampleThinking,true);

// 3. Disabled control (e.g., Legacy recall or unsupported older worker) is excluded from collect.
inputs.LayerwiseSampleThinking.disabled=true;
assert.equal(context.collect().parameters.LayerwiseSampleThinking,undefined);

// 4. Verify launcher.js & monitor.js contain status/row wiring for sample_thinking.
assert.ok(source.includes('sample_thinking_default'),'launcher.js must gate on profile.sample_thinking_default');
assert.ok(source.includes('o?.sample_thinking'),'launcher.js must display observed sample_thinking in runtime details');
const monitor=fs.readFileSync(path.join(__dirname,'monitor/monitor.js'),'utf8');
assert.ok(monitor.includes("'LayerwiseSampleThinking'")&&monitor.includes('scoring.sample_thinking'),
  'monitor.js must display LayerwiseSampleThinking status row');

console.log('PASS LayerwiseSampleThinking UI draft/collect/gating/status checks');
