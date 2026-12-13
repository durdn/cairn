import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import YAML from 'yaml';
import { useZapMemory } from '../web-compaction.mjs';
import { provider, model } from '../web-agent.mjs';

test('installer preserves other providers, backs up once, and rejects conflicting routes', t => {
  const root = mkdtempSync(join(tmpdir(), 'zap test-'));
  t.after(() => rmSync(root, {recursive:true, force:true}));
  const dir = join(root, 'profiles/web');
  mkdirSync(dir, {recursive:true});
  const file = join(dir, 'cordis.patch.yml');
  const original = YAML.stringify([
    {id:'llm-pi-ai', config:{providers:{original:{api:'demo'}}}},
    {id:'preset-demo', config:{plugins:[{id:'compaction', config:[{id:'compaction-basic'}]}]}}
  ]);
  writeFileSync(file, original);
  const run = () => execFileSync(process.execPath, [fileURLToPath(new URL('../../register-zap-model.mjs', import.meta.url))],
    {env:{...process.env, DSH_HOME:root}, stdio:'pipe'});
  run();
  const installed = readFileSync(file, 'utf8');
  const data = YAML.parse(installed);
  assert.equal(data[0].config.providers[provider].models[0].id, model);
  assert.equal(data[0].config.providers.original.api, 'demo');
  assert.equal(data[1].config.plugins[0].config[0].id, 'inkling-zap-compaction');
  assert.match(data[2].insert[0].name, /web-agent\.mjs$/);
  run();
  assert.equal(readFileSync(file, 'utf8'), installed);
  const backups = readdirSync(dir).filter(x => x.includes('.before-zap-'));
  assert.equal(backups.length, 1);
  assert.equal(readFileSync(join(dir, backups[0]), 'utf8'), original);
  const custom = installed.replace('18269', '18888');
  writeFileSync(file, custom);
  assert.throws(run);
  assert.equal(readFileSync(file, 'utf8'), custom);
});

test('only automatic compaction on the Zap route is bypassed', async () => {
  const original = () => 'compact';
  const service = {compactIfNeeded: original};
  const restore = useZapMemory(service);
  const config = {provider, model};
  const agent = {session:{requestHeader:() => ({config})}};
  assert.equal(await service.compactIfNeeded(agent,'pressure'), null);
  assert.equal(await service.compactIfNeeded(agent,'manual'), 'compact');
  config.model = 'other';
  assert.equal(await service.compactIfNeeded(agent,'pressure'), 'compact');
  restore();
  assert.equal(service.compactIfNeeded, original);
});
