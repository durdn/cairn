import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import test from 'node:test';
import { durableStream } from '../web-responses.mjs';

test('DSH resumes with the saved response ID and only the new tool result', async (t) => {
  const requests = [];
  const server = createServer(async (req, res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    requests.push({ url: req.url, headers: req.headers, body: JSON.parse(body) });
    res.setHeader('Content-Type', 'application/json');
    res.end(
      JSON.stringify({
        id: 'resp_' + requests.length,
        status: 'completed',
        output: [{ type: 'function_call', call_id: 'call_read', name: 'read', arguments: '{}' }],
        usage: { input_tokens: 12, output_tokens: 7, total_tokens: 19 },
      }),
    );
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const url = 'http://127.0.0.1:' + server.address().port + '/v1';
  const tools = [{ name: 'read', description: 'Read a file', parameters: { type: 'object' } }];
  const user = {
    id: 'u1',
    role: 'user',
    content: [{ type: 'text', text: 'Read the old ledger.' }],
  };
  async function turn(messages) {
    const chunks = [];
    const options = {
      sessionId: 'test-chat',
      model: 'inkling-2-mini:zap',
      system: 'Dispatch',
      tools,
      messages,
    };
    for await (const chunk of durableStream(options, url, 'test-capability', () =>
      assert.fail('unexpected fallback'),
    )) {
      chunks.push(chunk);
    }
    return chunks.at(-1);
  }
  const first = await turn([user]);
  const assistant = { id: 'a1', role: 'assistant', source: { replayState: first.replayState } };
  const reply = {
    id: 't1',
    role: 'tool',
    toolCallId: 'call_read',
    content: [{ type: 'text', text: 'Dock 17' }],
  };
  await turn([user, assistant, reply]);
  await turn([user, assistant, reply]);
  assert.equal(requests[0].body.instructions, 'Dispatch');
  assert.equal(requests[0].body.tools[0].name, 'read');
  assert.equal(requests[1].url, '/v1/responses');
  assert.equal(requests[1].headers['x-inkling-chat'], 'test-chat');
  assert.equal(requests[1].headers['idempotency-key'], requests[2].headers['idempotency-key']);
  assert.equal(requests[1].body.previous_response_id, 'resp_1');
  assert.deepEqual(requests[1].body.input, [
    { type: 'function_call_output', call_id: 'call_read', output: 'Dock 17' },
  ]);
  assert.ok(!('instructions' in requests[1].body) && !('tools' in requests[1].body));
  await assert.rejects(
    turn([{ ...user, id: 'edited' }, assistant, reply]),
    /history or tool configuration changed/,
  );
  assert.equal(requests.length, 3);
});

test('only Zap bypasses DSH transcript pressure and disposal restores the hook', async () => {
  const { provider, model } = await import('../web-agent.mjs');
  const { useZapMemory } = await import('../web-compaction.mjs');
  class Engine {
    async compactIfNeeded(agent, trigger) { return 'summary-' + trigger; }
  }
  const engine = new Engine();
  const target = { provider, model };
  const agent = { session: { requestHeader: () => ({ config: target }) } };
  const undo = useZapMemory(engine);
  assert.equal(await engine.compactIfNeeded(agent, 'pressure'), null);
  assert.equal(await engine.compactIfNeeded(agent, 'context-overflow'), null);
  assert.equal(await engine.compactIfNeeded(agent, 'manual'), 'summary-manual');
  target.model = 'another-model';
  assert.equal(await engine.compactIfNeeded(agent, 'pressure'), 'summary-pressure');
  target.model = model;
  undo();
  assert.equal(engine.compactIfNeeded, Engine.prototype.compactIfNeeded);
});
