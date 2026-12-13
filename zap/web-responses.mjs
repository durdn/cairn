// DSH persists the response cursor in the assistant message's replay metadata.
import { createHash } from 'node:crypto';
import { request } from 'node:http';

const hash = (value) => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const messageIds = (messages) => hash(messages.map((m) => [m.role, m.id]));
const cursorOf = (message) => message.source?.replayState?.response;
const toolList = (options) =>
  (options.tools ?? [])
    .filter((t) => !t.deferLoading)
    .map(({ name, description, parameters }) => ({
      type: 'function',
      name,
      description,
      parameters,
    }));

function inputItem(message) {
  const text = message.content
    .map((block) => {
      if (block.type !== 'text') throw Error('The private Zap route requires text input.');
      return block.text;
    })
    .join('\n');
  if (message.role === 'tool')
    return {
      type: 'function_call_output',
      call_id: message.toolCallId,
      output: text || '(no output)',
    };
  return { role: message.role, content: text };
}

function post(url, headers, body, signal) {
  // The native runner buffers until commit. Node's fetch headers timeout can
  // otherwise cut off a healthy long decode before the one-hour route timeout.
  return new Promise((resolve, reject) => {
    const req = request(url, { method: 'POST', headers, signal }, (res) => {
      const chunks = [];
      res.on('data', (chunk) => chunks.push(chunk));
      res.on('error', reject);
      res.on('end', () => {
        try {
          const data = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          if (res.statusCode !== 200)
            throw Error(data.error?.message ?? 'Zap returned HTTP ' + res.statusCode);
          resolve(data);
        } catch (error) {
          reject(error);
        }
      });
    });
    req.on('error', reject);
    req.end(JSON.stringify(body));
  });
}

export async function* durableStream(options, baseURL, capability, fallback) {
  const messages = options.messages;
  const last = messages.findLastIndex((message) => message.role === 'assistant');
  const cursor = last < 0 ? null : cursorOf(messages[last]);
  // Chats started by older versions keep their original wire projection.
  if (options.purpose || !options.sessionId || (last >= 0 && cursor?.kind !== 'inkling-zap')) {
    yield* fallback();
    return;
  }
  const tools = toolList(options);
  const initialConfig = hash([options.system ?? '', tools]);
  if (
    cursor &&
    (cursor.inputIds !== messageIds(messages.slice(0, last)) ||
      cursor.session !== String(options.sessionId) ||
      cursor.config !== initialConfig)
  ) {
    throw Error('The DSH history or tool configuration changed before the saved Zap response.');
  }
  const suffix = messages.slice(last + 1);
  if (suffix.some((m) => m.content.some((b) => b.type !== 'text'))) {
    if (!cursor) {
      yield* fallback();
      return;
    }
    throw Error('This Inkling Zap conversation accepts text and text tool results.');
  }
  const body = {
    model: options.model,
    input: suffix.map(inputItem),
    max_output_tokens: options.maxTokens ?? 32768,
    reasoning: { effort: options.reasoningEffort ?? 'high' },
  };
  if (cursor) body.previous_response_id = cursor.id;
  else {
    body.tools = tools;
    if (options.system) body.instructions = options.system;
  }
  if (options.temperature !== undefined) body.temperature = options.temperature;
  const id = hash([
    String(options.sessionId),
    cursor?.id ?? null,
    suffix.map((m) => m.id ?? m.content),
  ]);
  const signals = [AbortSignal.timeout(3600000)];
  if (options.signal) signals.push(options.signal);
  const data = await post(
    baseURL + '/responses',
    {
      'Content-Type': 'application/json',
      Authorization: 'Bearer ' + capability,
      'X-Inkling-Chat': String(options.sessionId),
      'Idempotency-Key': id,
    },
    body,
    AbortSignal.any(signals),
  );
  let index = 0;
  let hasCalls = false;
  for (const item of data.output) {
    let block, delta;
    if (item.type === 'function_call') {
      hasCalls = true;
      block = { type: 'tool-call', id: item.call_id, name: item.name, arguments: item.arguments };
      delta = {
        type: 'tool-call-delta',
        index,
        id: item.call_id,
        name: item.name,
        argumentsDelta: item.arguments,
      };
    } else if (item.type === 'reasoning' || item.type === 'message') {
      const reasoning = item.type === 'reasoning';
      const text = (reasoning ? item.summary : item.content).map((part) => part.text).join('');
      block = { type: reasoning ? 'reasoning' : 'text', text };
      delta = { type: reasoning ? 'reasoning-delta' : 'text-delta', index, text };
    } else {
      throw Error('Unrecognized private Zap response item');
    }
    yield { type: 'block-start', index, blockType: block.type };
    yield delta;
    yield { type: 'block-end', index, block };
    index++;
  }
  yield {
    type: 'usage',
    usage: {
      inputTokens: data.usage.input_tokens,
      outputTokens: data.usage.output_tokens,
      totalTokens: data.usage.total_tokens,
    },
  };
  const response = {
    kind: 'inkling-zap',
    version: 1,
    id: data.id,
    session: String(options.sessionId),
    config: initialConfig,
    inputIds: messageIds(messages),
  };
  yield {
    type: 'finish',
    reason: {
      kind: hasCalls ? 'tool-calls' : data.status === 'incomplete' ? 'max-tokens' : 'stop',
    },
    replayState: { response },
  };
}
