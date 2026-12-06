import type {RNLlamaOAICompatibleMessage, ToolCall} from 'llama.rn';

import {
  ApiCompletionParams,
  CompletionParams,
  CompletionResult,
  toApiCompletionParams,
} from '../../utils/completionTypes';

export const DEFAULT_MAX_TOKENS = 1024;
export const MAX_TOKENS_LIMIT = 32768;

export interface WireError {
  status: number;
  message: string;
  type: string;
  code: string;
}

export interface WireToolCall {
  id: string;
  type: 'function';
  function: {
    name: string;
    arguments: string;
  };
}

export interface WireToolCallDelta extends WireToolCall {
  index: number;
}

export type WireMessage = RNLlamaOAICompatibleMessage & {
  tool_calls?: ToolCall[];
  tool_call_id?: string;
  name?: string;
};

export interface ValidatedChat {
  messages: WireMessage[];
  nPredict: number;
  stop: string[] | undefined;
  sampling: Partial<CompletionParams>;
  responseFormat: CompletionParams['response_format'] | undefined;
  enableThinking: boolean | undefined;
  tools: Json[] | undefined;
  toolChoice: 'none' | 'auto' | 'required' | undefined;
  parallelToolCalls: boolean | undefined;
  stream: boolean;
  includeUsage: boolean;
}

export type ValidatedChatRequest =
  | {ok: true; request: ValidatedChat}
  | {ok: false; error: WireError};

type Json = Record<string, unknown>;

const ROLES = new Set(['system', 'user', 'assistant', 'tool']);

const SAMPLING_FIELDS: [string, keyof CompletionParams][] = [
  ['temperature', 'temperature'],
  ['top_p', 'top_p'],
  ['top_k', 'top_k'],
  ['min_p', 'min_p'],
  ['seed', 'seed'],
  ['frequency_penalty', 'penalty_freq'],
  ['presence_penalty', 'penalty_present'],
  ['repeat_penalty', 'penalty_repeat'],
];

class RequestError extends Error {
  constructor(
    message: string,
    readonly code: 'invalid_request' | 'unsupported_parameter',
  ) {
    super(message);
  }
}

const isObject = (value: unknown): value is Json =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isPresent = (value: unknown) => value !== undefined && value !== null;

function unsupported(name: string): never {
  throw new RequestError(`${name} is not supported`, 'unsupported_parameter');
}

function invalid(message: string): never {
  throw new RequestError(message, 'invalid_request');
}

function rejectUnsupported(body: Json) {
  if (isPresent(body.n) && body.n !== 1) {
    unsupported('n');
  }
  if (body.logprobs === true) {
    unsupported('logprobs');
  }
}

function parseTools(raw: unknown): Json[] | undefined {
  if (!isPresent(raw)) {
    return undefined;
  }
  if (!Array.isArray(raw)) {
    invalid('tools must be an array');
  }
  if (raw.length === 0) {
    return undefined;
  }
  return raw.map(item => {
    if (
      !isObject(item) ||
      item.type !== 'function' ||
      !isObject(item.function)
    ) {
      invalid('each tool must have type "function" and a function object');
    }
    const fn = item.function;
    if (typeof fn.name !== 'string' || fn.name.trim().length === 0) {
      invalid('each tool function needs a non-empty string name');
    }
    if (isPresent(fn.parameters) && !isObject(fn.parameters)) {
      invalid('tool function.parameters must be an object');
    }
    return {
      type: 'function',
      function: {
        name: fn.name.trim(),
        ...(typeof fn.description === 'string'
          ? {description: fn.description}
          : {}),
        ...(isObject(fn.parameters) ? {parameters: fn.parameters} : {}),
        ...(typeof fn.strict === 'boolean' ? {strict: fn.strict} : {}),
      },
    };
  });
}

function parseToolChoice(
  raw: unknown,
  tools: Json[] | undefined,
): {
  tools: Json[] | undefined;
  toolChoice: 'none' | 'auto' | 'required' | undefined;
} {
  if (!isPresent(raw)) {
    return {tools, toolChoice: undefined};
  }
  if (raw === 'none' || raw === 'auto') {
    return {tools, toolChoice: tools ? raw : undefined};
  }
  if (raw === 'required') {
    if (!tools || tools.length === 0) {
      invalid('tool_choice "required" requires non-empty tools');
    }
    return {tools, toolChoice: 'required'};
  }
  if (isObject(raw) && raw.type === 'function' && isObject(raw.function)) {
    const name =
      typeof raw.function.name === 'string' ? raw.function.name.trim() : '';
    if (!name) {
      invalid('tool_choice function selector needs a non-empty name');
    }
    if (!tools || tools.length === 0) {
      invalid('tool_choice function selector requires non-empty tools');
    }
    const matched = tools.find(t => (t.function as Json).name === name);
    if (!matched) {
      invalid(`tool_choice references unknown tool "${name}"`);
    }
    return {tools: [matched], toolChoice: 'required'};
  }
  invalid(
    'tool_choice must be "none", "auto", "required", or a function selector',
  );
}

function parseParallelToolCalls(raw: unknown): boolean | undefined {
  if (!isPresent(raw)) {
    return undefined;
  }
  if (typeof raw !== 'boolean') {
    invalid('parallel_tool_calls must be a boolean');
  }
  return raw;
}

function messageContent(content: unknown, allowNull: boolean): string {
  if (allowNull && (content === null || content === undefined)) {
    return '';
  }
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    invalid('message content must be a string or an array of parts');
  }
  return content
    .map(part => {
      if (!isObject(part) || part.type !== 'text') {
        unsupported('non-text content parts');
      }
      if (typeof part.text !== 'string') {
        invalid('text parts need a string text');
      }
      return part.text;
    })
    .join('');
}

function parseAssistantToolCalls(
  raw: unknown,
  msgIndex: number,
): ToolCall[] | undefined {
  if (!isPresent(raw)) {
    return undefined;
  }
  if (!Array.isArray(raw)) {
    invalid('tool_calls must be an array');
  }
  if (raw.length === 0) {
    return undefined;
  }
  return raw.map((tc, tcIndex) => {
    if (
      !isObject(tc) ||
      (tc.type !== undefined && tc.type !== 'function') ||
      !isObject(tc.function)
    ) {
      invalid('each tool_call must be a function call object');
    }
    const fn = tc.function;
    if (typeof fn.name !== 'string' || fn.name.trim().length === 0) {
      invalid('each tool_call function needs a non-empty string name');
    }
    let args: string;
    if (typeof fn.arguments === 'string') {
      args = fn.arguments;
    } else if (isObject(fn.arguments)) {
      args = JSON.stringify(fn.arguments);
    } else if (!isPresent(fn.arguments)) {
      args = '{}';
    } else {
      invalid('tool_calls function.arguments must be a string or object');
    }
    const id =
      typeof tc.id === 'string' && tc.id.trim().length > 0
        ? tc.id.trim()
        : `call_hist_${msgIndex}_${tcIndex}`;
    return {
      id,
      type: 'function' as const,
      function: {name: fn.name.trim(), arguments: args},
    };
  });
}

function toMessages(messages: unknown): WireMessage[] {
  if (!Array.isArray(messages) || messages.length === 0) {
    invalid('messages must be a non-empty array');
  }
  return messages.map((message, msgIndex) => {
    if (!isObject(message) || !ROLES.has(message.role as string)) {
      invalid('each message needs a role of system, user, assistant or tool');
    }
    const role = message.role as string;
    if (role === 'assistant') {
      const msg: WireMessage = {
        role,
        content: messageContent(message.content, true),
      };
      if (
        typeof message.reasoning_content === 'string' &&
        message.reasoning_content.length > 0
      ) {
        msg.reasoning_content = message.reasoning_content;
      }
      const toolCalls = parseAssistantToolCalls(message.tool_calls, msgIndex);
      if (toolCalls) {
        msg.tool_calls = toolCalls;
      }
      return msg;
    }
    if (role === 'tool') {
      if (
        typeof message.tool_call_id !== 'string' ||
        message.tool_call_id.trim().length === 0
      ) {
        invalid('tool messages need a non-empty tool_call_id');
      }
      const msg: WireMessage = {
        role,
        tool_call_id: message.tool_call_id.trim(),
        content: messageContent(message.content, true),
      };
      if (typeof message.name === 'string' && message.name.trim().length > 0) {
        msg.name = message.name.trim();
      }
      return msg;
    }
    return {
      role,
      content: messageContent(message.content, false),
    };
  });
}

function finiteOrAbsent(body: Json, name: string): number | undefined {
  const value = body[name];
  if (!isPresent(value)) {
    return undefined;
  }
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    invalid(`${name} must be a number`);
  }
  return value;
}

function maxTokens(body: Json): number {
  const requested =
    finiteOrAbsent(body, 'max_completion_tokens') ??
    finiteOrAbsent(body, 'max_tokens');
  if (requested === undefined || requested <= 0) {
    return DEFAULT_MAX_TOKENS;
  }
  return Math.min(MAX_TOKENS_LIMIT, Math.max(1, Math.floor(requested)));
}

function clientStop(stop: unknown): string[] | undefined {
  if (!isPresent(stop)) {
    return undefined;
  }
  const requested = typeof stop === 'string' ? [stop] : stop;
  if (
    !Array.isArray(requested) ||
    requested.some(word => typeof word !== 'string')
  ) {
    invalid('stop must be a string or an array of strings');
  }
  return requested as string[];
}

function sampling(body: Json): Partial<CompletionParams> {
  const fields: Json = {};
  for (const [name, key] of SAMPLING_FIELDS) {
    const value = finiteOrAbsent(body, name);
    if (value !== undefined) {
      fields[key] = value;
    }
  }
  return fields as Partial<CompletionParams>;
}

function requestedThinking(body: Json): boolean | undefined {
  const kwargs = body.chat_template_kwargs;
  if (isObject(kwargs) && typeof kwargs.enable_thinking === 'boolean') {
    return kwargs.enable_thinking;
  }
  return undefined;
}

/**
 * Checks an OpenAI chat-completion body without reading any app state. Fields
 * the server cannot honour are rejected, not dropped, so a client never
 * mistakes an ignored tool or image for a model that declined it.
 */
export function validateChatRequest(body: unknown): ValidatedChatRequest {
  try {
    if (!isObject(body)) {
      invalid('request body must be a JSON object');
    }
    rejectUnsupported(body);
    const parsedTools = parseTools(body.tools);
    const {tools, toolChoice} = parseToolChoice(body.tool_choice, parsedTools);
    const parallelToolCalls = parseParallelToolCalls(body.parallel_tool_calls);
    const streamOptions = body.stream_options;
    return {
      ok: true,
      request: {
        messages: toMessages(body.messages),
        nPredict: maxTokens(body),
        stop: clientStop(body.stop),
        sampling: sampling(body),
        responseFormat: isObject(body.response_format)
          ? (body.response_format as CompletionParams['response_format'])
          : undefined,
        enableThinking: requestedThinking(body),
        tools,
        toolChoice,
        parallelToolCalls,
        stream: body.stream === true,
        includeUsage:
          isObject(streamOptions) && streamOptions.include_usage === true,
      },
    };
  } catch (error) {
    if (error instanceof RequestError) {
      return {
        ok: false,
        error: {
          status: 400,
          message: error.message,
          type: 'invalid_request_error',
          code: error.code,
        },
      };
    }
    throw error;
  }
}

export function buildChatParams(
  chat: ValidatedChat,
  base: CompletionParams,
  stopWords: string[] = [],
): ApiCompletionParams {
  const params: CompletionParams = {
    ...base,
    messages: chat.messages,
    n_predict: chat.nPredict,
    stop: chat.stop ? [...new Set([...stopWords, ...chat.stop])] : stopWords,
    ...chat.sampling,
  };
  if (chat.responseFormat) {
    params.response_format = chat.responseFormat;
  }
  const enableThinking = chat.enableThinking ?? base.enable_thinking;

  const apiParams = toApiCompletionParams(params);
  apiParams.reasoning_format = 'auto';
  if (enableThinking !== undefined) {
    apiParams.enable_thinking = enableThinking;
    apiParams.chat_template_kwargs = {
      ...apiParams.chat_template_kwargs,
      enable_thinking: enableThinking,
    };
  }
  if (chat.tools && chat.tools.length > 0) {
    apiParams.tools = chat.tools;
    apiParams.jinja = true;
    apiParams.parallel_tool_calls = chat.parallelToolCalls ?? true;
    if (chat.toolChoice !== undefined) {
      apiParams.tool_choice = chat.toolChoice;
    }
  }
  return apiParams;
}

export interface CompletionIds {
  id: string;
  /** Unix seconds at request start. */
  created: number;
  model: string;
}

export function newCompletionIds(
  model: string,
  now: number = Date.now(),
): CompletionIds {
  const random = Math.random().toString(36).slice(2, 14);
  return {id: `chatcmpl-${random}`, created: Math.floor(now / 1000), model};
}

export function normalizeToolCalls(
  raw: ToolCall[] | undefined,
  ids: CompletionIds,
): WireToolCall[] {
  if (!raw || raw.length === 0) {
    return [];
  }
  const seed = ids.id.replace(/^chatcmpl-/, '');
  return raw
    .filter(
      tc =>
        typeof tc.function?.name === 'string' &&
        tc.function.name.trim().length > 0,
    )
    .map((tc, index) => ({
      id:
        typeof tc.id === 'string' && tc.id.trim().length > 0
          ? tc.id
          : `call_${seed}_${index}`,
      type: 'function' as const,
      function: {
        name: tc.function.name,
        arguments:
          typeof tc.function.arguments === 'string'
            ? tc.function.arguments
            : JSON.stringify(tc.function.arguments ?? {}),
      },
    }));
}

export function toToolCallDeltas(
  toolCalls: WireToolCall[],
): WireToolCallDelta[] {
  return toolCalls.map((tc, index) => ({index, ...tc}));
}

export function finishReason(
  result: CompletionResult,
): 'length' | 'stop' | 'tool_calls' {
  if (result.stopped_limit || result.context_full) {
    return 'length';
  }
  const hasToolCalls = result.tool_calls?.some(
    tc =>
      typeof tc.function?.name === 'string' &&
      tc.function.name.trim().length > 0,
  );
  return hasToolCalls ? 'tool_calls' : 'stop';
}

export function usageOf(result: CompletionResult) {
  const promptTokens = result.tokens_evaluated ?? 0;
  const completionTokens = result.tokens_predicted ?? 0;
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
  };
}

export function toCompletion(result: CompletionResult, ids: CompletionIds) {
  const toolCalls = normalizeToolCalls(result.tool_calls, ids);
  const rawContent = result.content ?? result.text;
  const content = toolCalls.length > 0 && !rawContent ? null : rawContent;
  return {
    id: ids.id,
    object: 'chat.completion',
    created: ids.created,
    model: ids.model,
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          content,
          ...(result.reasoning_content
            ? {reasoning_content: result.reasoning_content}
            : {}),
          ...(toolCalls.length > 0 ? {tool_calls: toolCalls} : {}),
        },
        finish_reason: finishReason(result),
      },
    ],
    usage: usageOf(result),
  };
}

export interface ChunkDelta {
  role?: 'assistant';
  content?: string;
  reasoning_content?: string;
  tool_calls?: WireToolCallDelta[];
}

export function toChunk(delta: ChunkDelta, ids: CompletionIds) {
  return {
    id: ids.id,
    object: 'chat.completion.chunk',
    created: ids.created,
    model: ids.model,
    choices: [{index: 0, delta, finish_reason: null}],
  };
}

export function toFinalChunk(
  result: CompletionResult,
  ids: CompletionIds,
  includeUsage: boolean,
) {
  return {
    id: ids.id,
    object: 'chat.completion.chunk',
    created: ids.created,
    model: ids.model,
    choices: [{index: 0, delta: {}, finish_reason: finishReason(result)}],
    ...(includeUsage ? {usage: usageOf(result)} : {}),
  };
}

export function errorBody(error: Omit<WireError, 'status'>) {
  return {
    error: {message: error.message, type: error.type, code: error.code},
  };
}
