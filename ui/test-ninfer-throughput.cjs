const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const code = fs.readFileSync(path.join(__dirname, 'monitor/monitor.js'), 'utf8');
const helpers = code.slice(code.indexOf('  const throughputTrendMs'), code.indexOf('  let throughputLog'));
const {parseNinferThroughput: parse, freshNinferThroughput: fresh, throughputPaths: paths} = vm.runInNewContext(
  helpers + ';({parseNinferThroughput,freshNinferThroughput,throughputPaths})', {number:Number.isFinite});
const at = new Date('2026-10-25T15:00:00.000').getTime();
const line = (body, interval='5.0s', time='15:00:00') =>
  `2026-10-25 ${time}.000  INFO  throughput | ${interval} | ${body} | running 1 (decode-ready 1) | batch 1.00\n`;
const log = text => ({running:true,backend:'ninfer',started_at:at-60000,text});
const native = line('decode 58.4 tok/s (292 tok)');
const snapshot = {sampled_at_ms:at+500};
const [sample] = parse(log(native));
assert.equal(sample.decode.rate,58.4);
assert.equal(sample.decode.tokens,292);
assert.equal(sample.seconds,5);
assert.equal(fresh(snapshot,sample),sample);
assert.equal(fresh({sampled_at_ms:at+13000},sample),null,'stale logs expire');
assert.equal(parse({...log(native),running:false}).length,0);
assert.equal(parse({...log(native),backend:'polystrata'}).length,0);
assert.equal(parse({...log(native),started_at:at+1}).length,0,'old session is rejected');
assert.equal(parse(log('user text: '+native)).length,0,'only anchored operational records count');
assert.equal(parse(log('\x1b[32m'+native+'\x1b[0m'))[0].decode.rate,58.4);
assert.equal(parse(log(line('prefill 1.20k tok/s (6,000 tok)')))[0].decode.rate,0,'omitted decode is zero');
const [combined] = parse(log(line('prefill 1.20k tok/s (6,000 tok) | decode 40.0 tok/s (20 tok)', '500 ms')));
assert.equal(combined.prefill.rate,1200);
assert.equal(combined.prefill.tokens,6000);
assert.equal(combined.seconds,0.5);
assert.equal(parse(log(native+line('decode n/a tok/s (292 tok)'))).at(-1).decode,null,'malformed latest does not keep an old rate');
const samples = parse(log(native+line('decode 20.0 tok/s (100 tok)', '5.0s', '15:00:05')+
  line('decode 45.0 tok/s (225 tok)', '5.0s', '15:00:20')));
const waveform = paths(samples,'decode',at+20000,samples.at(-1));
assert.equal((waveform.line.match(/M/g) || []).length,2,'missing intervals break the trend line');
assert.match(waveform.line,/H[\d.]+V[\d.]+H/,'consecutive intervals share a step');
assert.match(waveform.marker,/^M238\.0,/);
assert.equal(paths(samples,'decode',at+85000,null).line,'','samples outside the window are discarded');
console.log('PASS: native rates and token counts, stale/session boundaries, log formats and trend gaps.');
