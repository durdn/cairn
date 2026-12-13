// Install the private Zap provider and its transport hook into the web profile.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import YAML from 'yaml';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {baseURL, model, name, provider} from './zap/web-model.mjs';

const file = path.join(process.env.DSH_HOME ?? path.join(os.homedir(), '.dsh'), 'profiles/web/cordis.patch.yml');
const legacyPlugin = {id:name, name:fileURLToPath(new URL('./zap/web-model.mjs', import.meta.url))};
const durablePlugin = {id:name, name:fileURLToPath(new URL('./zap/web-durable.mjs', import.meta.url))};
const plugin = {id:name, name:fileURLToPath(new URL('./zap/web-agent.mjs', import.meta.url))};
const outputTokens = 32768;
const route = {
  displayName:'Local Inkling Zap', api:'openai-completions', baseURL,
  timeoutMs:3600000, streamIdleTimeoutMs:3600000, retryPolicy:{mode:'normal',maxRetries:0},
  reasoning:'high', defaultMaxTokens:outputTokens,
  compat:{supportsStore:false,supportsDeveloperRole:false,supportsReasoningEffort:true,thinkingFormat:'openai',maxTokensField:'max_tokens'},
  // DSH budgets from visible history. The runner enforces its 180224-token physical limit after zaps.
  models:[{id:model,name:'Inkling 2 Mini Zap',contextWindow:1048576,maxTokens:outputTokens,input:['text'],
    reasoningEfforts:{off:'none',minimal:'minimal',low:'low',medium:'medium',high:'high',xhigh:'xhigh',max:'max'}}],
};
const source = fs.readFileSync(file, 'utf8');
const parse = {customTags:[{tag:'tag:yaml.org,2002:js',resolve:v=>v}]};
const doc = YAML.parseDocument(source, parse);
assert(!doc.errors.length, 'Invalid existing DSH configuration');
const providers = doc.contents.items.find(row=>row.get('id')==='llm-pi-ai')?.getIn(['config','providers'],true);
assert(YAML.isMap(providers) && providers.items.length, 'Expected an initialized llm-pi-ai provider map');
let guards = 0;
const expected = doc.toJS();
const existing = providers.get(provider,true);
const installed = expected.flatMap(row=>row.insert??[]).find(row=>row.id===name);
const previousRoute = {...route, defaultMaxTokens:4096, streamIdleTimeoutMs:600000,
  models:route.models.map(({maxTokens, ...entry})=>entry)};
const upgrading = existing && isDeepStrictEqual(existing.toJSON(), previousRoute);
if (existing && !upgrading) assert(isDeepStrictEqual(existing.toJSON(),route),'The Zap provider already has a different configuration');
const upgradePlugin = installed && [legacyPlugin,durablePlugin].some(entry=>isDeepStrictEqual(installed,entry));
if (installed && !upgradePlugin) assert(isDeepStrictEqual(installed,plugin),'The Zap plugin already has a different configuration');
let updated = source;
if (!existing || upgrading) {
  const start = existing ? providers.items.find(item=>item.key.value===provider).key.range[0] : providers.range[0];
  const at = source.lastIndexOf('\n',start-1)+1;
  const indent = source.slice(at,start);
  assert(/^ +$/.test(indent));
  const yaml = YAML.stringify({[provider]:route}).trimEnd().split('\n').map(line=>indent+line).join('\n')+'\n';
  updated=source.slice(0,at)+yaml+source.slice(existing ? existing.range[1] : at);
  expected.find(row=>row.id==='llm-pi-ai').config.providers[provider]=route;
}
if (upgradePlugin) {
  updated = updated.replace(installed.name,plugin.name);
  installed.name = plugin.name;
}
if (!installed) {
  updated=updated.trimEnd()+'\n'+YAML.stringify([{insert:[plugin]}]);
  expected.push({insert:[plugin]});
}
// DSH isolates its compaction service inside each agent preset. Install
// the route guard next to that service so its lifetime follows the agent.
const guard = {id:'inkling-zap-compaction', name:fileURLToPath(new URL('./zap/web-compaction.mjs',import.meta.url))};
const parsed = YAML.parseDocument(updated,parse);
for (const preset of [...parsed.contents.items].reverse()) {
  if (!preset.get('id')?.startsWith('preset-')) continue;
  const group = preset.getIn(['config','plugins'],true)?.items.find(item=>item.get('id')==='compaction');
  if (!group) continue;
  guards++;
  const list = group.get('config',true);
  const existingGuard = list.items.find(item=>item.get('id')===guard.id);
  if (existingGuard) {
    assert(isDeepStrictEqual(existingGuard.toJSON(),guard),'A different Zap compaction guard is installed');
    continue;
  }
  assert(list.items.some(item=>item.get('id')==='compaction-basic'));
  const start = list.range[0];
  const at = updated.lastIndexOf('\n',start-1)+1;
  const indent = updated.slice(at,start);
  assert(/^ +$/.test(indent));
  const yaml = YAML.stringify([guard]).trimEnd().split('\n').map(line=>indent+line).join('\n')+'\n';
  updated=updated.slice(0,at)+yaml+updated.slice(at);
  const config = expected.find(row=>row.id===preset.get('id')).config.plugins;
  config.find(item=>item.id==='compaction').config.unshift(guard);
}
assert(guards, 'Expected a DSH preset with compaction-basic. No changes made');
assert(isDeepStrictEqual(YAML.parse(updated,parse),expected),'Unexpected change in web configuration');
if (updated!==source) {
  const stage=fs.mkdtempSync(path.join(path.dirname(file),'.zap-install-'));
  try {
    fs.writeFileSync(path.join(stage,'staged'),updated,{mode:0o600});
    assert(fs.readFileSync(file,'utf8')===source,'DSH settings changed during registration');
    fs.writeFileSync(file+'.before-zap-'+Date.now(),source,{flag:'wx',mode:0o600});
    fs.renameSync(path.join(stage,'staged'),file);
  } finally { fs.rmSync(stage,{recursive:true,force:true}); }
}
console.log(updated===source?'Inkling Zap already installed':'Inkling Zap registered in DSH web');
