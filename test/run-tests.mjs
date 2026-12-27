// 离线回归测试：不联网、不加载 DSH 运行时，用 mock LLM 覆盖核心逻辑与失败回退。
import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Config, apply } from '../index.js'
import { AUXILIARY_SETTINGS_NS, AUXILIARY_TASK_ID } from '../index.js'
import {
  FEEDBACK_WINDOW_MS,
  LearningStore,
  MAX_PREFERENCE_CHARS,
  MAX_PREFERENCE_ENTRIES,
  MAX_INJECTED_PREFERENCES_CHARS,
  isMetaInstruction,
  appendPreferencesToPrompt,
  defaultLearningFile,
  isOptimizerFeedback,
} from '../lib/learning.js'
import {
  MAX_TOGGLE_SESSIONS,
  STATE_ROUTE_PATH,
  createSessionToggleStore,
  createStateHandler,
  isValidSessionId,
} from '../lib/toggle.js'
import {
  DEFAULT_CONFIG,
  DEFAULT_SYSTEM_PROMPT,
  OPTIMIZE_PURPOSE,
  ResponseTextCollector,
  buildOptimizedMessage,
  normalizeConfig,
  optimizableText,
  optimizeTextWithModel,
  resolveRoute,
  rewriteMessages,
  sanitizeOptimizedOutput,
  textOfMessage,
} from '../lib/optimizer.js'

let passed = 0
async function check(name, fn) {
  await fn()
  passed += 1
  console.log('ok', passed, '-', name)
}

const defaultConfig = normalizeConfig({})

function userMessage(content, id = 'msg-user-1') {
  return { id, role: 'user', content, source: { kind: 'user' } }
}

function textMessage(text, id) {
  return userMessage([{ type: 'text', text }], id)
}

function contextMessage(text, id = 'msg-context-1', kind = 'runtime-context') {
  return { id, role: 'user', content: [{ type: 'text', text }], source: { kind } }
}

function textChunks(text, finish = { kind: 'stop' }) {
  const cut = Math.max(1, Math.floor(text.length / 2))
  return [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text: text.slice(0, cut) },
    { type: 'text-delta', index: 0, text: text.slice(cut) },
    { type: 'block-end', index: 0, block: { type: 'text', text } },
    { type: 'finish', reason: finish },
  ]
}

/** 构造与真实 LlmRuntime 形状一致的 mock：prepareCall 返回 config 与一次性 stream。 */
function createMockLlm(responder) {
  const calls = { prepare: [], stream: [] }
  let seq = 0
  return {
    calls,
    async prepareCall(config, signal, configure) {
      calls.prepare.push({ config, signal })
      if (signal?.aborted) throw new Error('aborted before prepare')
      const modelInfo = {
        provider: config.provider,
        id: config.model,
        name: config.model,
        reasoning: { efforts: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }] },
      }
      const controls = typeof configure === 'function' ? configure({ ...config }, modelInfo) : { ...config }
      const resolved = Object.freeze({ ...config, ...controls })
      seq += 1
      return {
        config: resolved,
        async *stream(options) {
          calls.stream.push(options)
          const out = responder(options, seq)
          yield* out
        },
      }
    },
  }
}

function createLogger() {
  const lines = []
  return {
    lines,
    info: (message) => lines.push({ level: 'info', message }),
    warn: (message) => lines.push({ level: 'warn', message }),
  }
}

await check('配置：默认值、冻结与自定义 systemPrompt', () => {
  assert.equal(defaultConfig.enabled, true)
  assert.equal(defaultConfig.provider, '')
  assert.equal(defaultConfig.model, '')
  assert.equal(defaultConfig.reasoningEffort, '')
  assert.equal(defaultConfig.maxOutputTokens, DEFAULT_CONFIG.maxOutputTokens)
  assert.equal(defaultConfig.timeoutMs, DEFAULT_CONFIG.timeoutMs)
  assert.equal(defaultConfig.minChars, 1)
  assert.equal(defaultConfig.maxChars, 24000)
  assert.equal(defaultConfig.appendOriginal, false)
  assert.equal(defaultConfig.systemPrompt, DEFAULT_SYSTEM_PROMPT)
  assert.equal(Object.isFrozen(defaultConfig), true)
  const custom = normalizeConfig({ systemPrompt: '  只做一件事  ', minChars: 0, provider: 'deepseek', model: 'deepseek-chat', unknownKey: 1 })
  assert.equal(custom.systemPrompt, '只做一件事')
  assert.equal(custom.minChars, 0)
  assert.equal(custom.provider, 'deepseek')
})

await check('配置：非法值给出明确错误', () => {
  assert.throws(() => normalizeConfig({ provider: 'deepseek' }), /同时填写/)
  assert.throws(() => normalizeConfig({ model: 'deepseek-chat' }), /同时填写/)
  assert.throws(() => normalizeConfig({ enabled: 'yes' }), /enabled/)
  assert.throws(() => normalizeConfig({ timeoutMs: 100 }), /timeoutMs/)
  assert.throws(() => normalizeConfig({ maxOutputTokens: 1.5 }), /maxOutputTokens/)
  assert.throws(() => normalizeConfig({ minChars: 100, maxChars: 50 }), /maxChars/)
  assert.throws(() => normalizeConfig({ appendOriginal: 1 }), /appendOriginal/)
  assert.throws(() => normalizeConfig('x'), /必须是对象/)
})

await check('消息文本提取：按顺序连接 text 块并忽略非文本块', () => {
  const message = userMessage([
    { type: 'text', text: '第一段' },
    { type: 'image', attachment: { id: 'img-1' } },
    { type: 'text', text: '第二段' },
  ])
  assert.equal(textOfMessage(message), '第一段\n第二段')
  assert.equal(textOfMessage({ content: [{ type: 'image' }] }), '')
  assert.equal(textOfMessage(undefined), '')
})

await check('消息筛选：只优化用户本人的非空文本且遵守长度阈值', () => {
  assert.equal(optimizableText(textMessage('  帮我看下报错  '), defaultConfig), '帮我看下报错')
  assert.equal(optimizableText(textMessage('   '), defaultConfig), null)
  assert.equal(optimizableText(contextMessage('工作区规则'), defaultConfig), null)
  assert.equal(optimizableText(userMessage([{ type: 'image' }]), defaultConfig), null)
  assert.equal(optimizableText({ id: 'm', role: 'assistant', content: [{ type: 'text', text: 'hello' }], source: { kind: 'user' } }, defaultConfig), null)
  assert.equal(optimizableText({ id: 'm', role: 'user', content: [{ type: 'text', text: 'hello' }] }, defaultConfig), null)
  const strict = normalizeConfig({ minChars: 4, maxChars: 6 })
  assert.equal(optimizableText(textMessage('三个字'), strict), null)
  assert.equal(optimizableText(textMessage('正好四个'), strict), '正好四个')
  assert.equal(optimizableText(textMessage('超过六个字的文本'), strict), null)
})

await check('改写消息：合并文本块、保留图片块、保留 id/role/source', () => {
  const image = { type: 'image', attachment: { id: 'img-1' } }
  const original = userMessage([{ type: 'text', text: '第一段' }, image, { type: 'text', text: '第二段' }], 'msg-42')
  const rewritten = buildOptimizedMessage(original, '优化后的完整提示词', defaultConfig)
  assert.notEqual(rewritten, original)
  assert.equal(rewritten.id, 'msg-42')
  assert.equal(rewritten.role, 'user')
  assert.deepEqual(rewritten.source, { kind: 'user' })
  assert.deepEqual(rewritten.content, [{ type: 'text', text: '优化后的完整提示词' }, image])
  assert.equal(original.content.length, 3)
  assert.equal(original.content[0].text, '第一段')
  const withOriginal = buildOptimizedMessage(textMessage('原始粗糙需求', 'msg-43'), '优化后的提示词', normalizeConfig({ appendOriginal: true }))
  assert.ok(withOriginal.content[0].text.startsWith('优化后的提示词'))
  assert.ok(withOriginal.content[0].text.includes('原始粗糙需求'))
  assert.ok(withOriginal.content[0].text.includes('原始消息（供对照'))
})

await check('输出清理：去空白、剥提示词围栏、保留代码围栏', () => {
  assert.equal(sanitizeOptimizedOutput('  优化后的提示词  \r\n'), '优化后的提示词')
  assert.equal(sanitizeOptimizedOutput('```markdown\n优化后的提示词\n```'), '优化后的提示词')
  assert.equal(sanitizeOptimizedOutput('```\n优化后的提示词\n```'), '优化后的提示词')
  assert.equal(sanitizeOptimizedOutput('```prompt\n请帮我写一个函数\n```'), '请帮我写一个函数')
  assert.equal(sanitizeOptimizedOutput('```python\nprint("hi")\n```'), '```python\nprint("hi")\n```')
  assert.equal(sanitizeOptimizedOutput('优化后的提示词\n```text\n附注\n```'), '优化后的提示词\n```text\n附注\n```')
  assert.equal(sanitizeOptimizedOutput(''), '')
  assert.equal(sanitizeOptimizedOutput('   \n  '), '')
  assert.equal(sanitizeOptimizedOutput(undefined), '')
  assert.equal(sanitizeOptimizedOutput(123), '')
})

await check('流式文本收集：拼接 delta、block-end 权威、忽略 reasoning 与工具块', () => {
  const collector = new ResponseTextCollector()
  collector.push({ type: 'block-start', index: 0, blockType: 'reasoning' })
  collector.push({ type: 'reasoning-delta', index: 0, text: '内心推理过程' })
  collector.push({ type: 'block-start', index: 1, blockType: 'text' })
  collector.push({ type: 'text-delta', index: 1, text: '前半' })
  collector.push({ type: 'text-delta', index: 1, text: '后半' })
  collector.push({ type: 'block-end', index: 1, block: { type: 'text', text: '最终文本' } })
  collector.push({ type: 'text-delta', index: 1, text: '迟到的尾巴' })
  assert.equal(collector.text(), '最终文本')
  assert.equal(collector.finish.kind, 'stop')

  const deltaOnly = new ResponseTextCollector()
  deltaOnly.push({ type: 'text-delta', index: 0, text: '甲' })
  deltaOnly.push({ type: 'reasoning-delta', index: 1, text: '忽略' })
  deltaOnly.push({ type: 'text-delta', index: 2, text: '乙' })
  deltaOnly.push({ type: 'finish', reason: { kind: 'stop' } })
  assert.equal(deltaOnly.text(), '甲乙')
  assert.equal(deltaOnly.finish.kind, 'stop')

  const tool = new ResponseTextCollector()
  tool.push({ type: 'tool-call-delta', index: 0, id: 'call-1', name: 'x', argumentsDelta: '{}' })
  tool.push({ type: 'block-end', index: 0, block: { type: 'tool-call', id: 'call-1', name: 'x', arguments: '{}' } })
  assert.equal(tool.text(), '')
})

await check('路由选择：配置独立模型优先，否则跟随当前步骤模型', () => {
  const selection = { provider: 'deepseek', model: 'deepseek-chat', reasoningEffort: 'high' }
  assert.deepEqual(resolveRoute(defaultConfig, selection), { provider: 'deepseek', model: 'deepseek-chat' })
  const dedicated = normalizeConfig({ provider: 'p2', model: 'm2' })
  assert.deepEqual(resolveRoute(dedicated, selection), { provider: 'p2', model: 'm2' })
  assert.equal(resolveRoute(defaultConfig, undefined), undefined)
  assert.equal(resolveRoute(defaultConfig, { provider: 'deepseek' }), undefined)
})

await check('辅助模型调用：路由、system、JSON 原文、purpose、最低推理档与输出清理', async () => {
  const llm = createMockLlm((options) => textChunks('```markdown\n请分析这段报错并给出修复步骤。\n```'))
  const config = normalizeConfig({})
  const text = '帮我看下这个报错，咋修'
  const output = await optimizeTextWithModel({
    llm, config, text, route: { provider: 'deepseek', model: 'deepseek-chat' }, sessionId: 'session-test-1',
  })
  assert.equal(output, '请分析这段报错并给出修复步骤。')
  assert.equal(llm.calls.prepare.length, 1)
  assert.equal(llm.calls.prepare[0].config.provider, 'deepseek')
  assert.equal(llm.calls.prepare[0].config.model, 'deepseek-chat')
  assert.equal(llm.calls.prepare[0].config.maxTokens, 2048)
  assert.equal(llm.calls.prepare[0].config.reasoningEffort, undefined)
  assert.equal(llm.calls.stream.length, 1)
  const options = llm.calls.stream[0]
  assert.equal(options.provider, 'deepseek')
  assert.equal(options.model, 'deepseek-chat')
  assert.equal(options.maxTokens, 2048)
  assert.equal(options.reasoningEffort, 'low')
  assert.equal(options.system, DEFAULT_SYSTEM_PROMPT)
  assert.equal(options.sessionId, 'session-test-1')
  assert.equal(options.purpose, OPTIMIZE_PURPOSE)
  assert.ok(options.signal instanceof AbortSignal)
  assert.equal(options.messages.length, 1)
  assert.equal(options.messages[0].role, 'user')
  const payload = JSON.parse(options.messages[0].content[0].text)
  assert.deepEqual(payload, { prompt: text })
  assert.equal('tools' in options, false)
})

await check('辅助模型调用：显式 reasoningEffort 被保留', async () => {
  const llm = createMockLlm(() => textChunks('优化后的提示词'))
  const config = normalizeConfig({ reasoningEffort: 'high', maxOutputTokens: 512 })
  const output = await optimizeTextWithModel({
    llm, config, text: '原始提示词', route: { provider: 'deepseek', model: 'deepseek-chat' },
  })
  assert.equal(output, '优化后的提示词')
  assert.equal(llm.calls.stream[0].reasoningEffort, 'high')
  assert.equal(llm.calls.stream[0].maxTokens, 512)
  assert.equal(llm.calls.stream[0].sessionId, undefined)
})

await check('辅助模型调用：error / max-tokens / tool-calls / aborted 结束都抛错', async () => {
  const cases = [
    [{ kind: 'error', failure: { message: '上游限流', code: 'RATE_LIMIT' } }, /上游限流/],
    [{ kind: 'aborted', failure: { message: '被中断', code: 'ABORTED' } }, /被中断/],
    [{ kind: 'max-tokens' }, /截断/],
    [{ kind: 'tool-calls' }, /异常原因/],
  ]
  for (const [finish, pattern] of cases) {
    const llm = createMockLlm(() => textChunks('部分输出', finish))
    await assert.rejects(
      optimizeTextWithModel({ llm, config: defaultConfig, text: '原始提示词', route: { provider: 'deepseek', model: 'deepseek-chat' } }),
      pattern,
    )
  }
})

await check('辅助模型调用：超时中止并给出明确原因', async () => {
  const llm = createMockLlm((options) => (async function* () {
    await new Promise((resolve) => {
      if (options.signal.aborted) return resolve()
      options.signal.addEventListener('abort', resolve, { once: true })
    })
    yield { type: 'finish', reason: { kind: 'aborted', failure: { message: 'aborted', code: 'ABORTED' } } }
  })())
  const config = normalizeConfig({ timeoutMs: 500 })
  const started = Date.now()
  await assert.rejects(
    optimizeTextWithModel({ llm, config, text: '原始提示词', route: { provider: 'deepseek', model: 'deepseek-chat' } }),
    /优化超时（500ms）/,
  )
  const elapsed = Date.now() - started
  assert.ok(elapsed >= 450 && elapsed < 3000, `耗时 ${elapsed}ms 不在预期范围`)
  assert.equal(llm.calls.stream[0].signal.aborted, true)
})

await check('改写流程：只优化用户消息，注入上下文与异常模型输出保持原样', async () => {
  const llm = createMockLlm(() => textChunks('请分析以下问题：数据加载时报错，找出根因并给出修复步骤。'))
  const logger = createLogger()
  const messages = [
    textMessage('数据加载报错了，帮我看看', 'msg-user-1'),
    contextMessage('工作区规则', 'msg-context-1'),
    { id: 'msg-other-1', role: 'user', content: [{ type: 'text', text: '其他插件的提示' }], source: { kind: 'other-plugin' } },
  ]
  const result = await rewriteMessages({
    llm, config: defaultConfig, modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
    messages, sessionId: 'session-test-2', logger,
  })
  assert.equal(result.changed, true)
  assert.equal(result.messages.length, 3)
  assert.equal(result.messages[0].content.length, 1)
  assert.equal(result.messages[0].content[0].text, '请分析以下问题：数据加载时报错，找出根因并给出修复步骤。')
  assert.equal(result.messages[0].id, 'msg-user-1')
  assert.equal(result.messages[1], messages[1])
  assert.equal(result.messages[2], messages[2])
  assert.equal(messages[0].content[0].text, '数据加载报错了，帮我看看')
  assert.equal(llm.calls.stream.length, 1)
  assert.equal(llm.calls.stream[0].sessionId, 'session-test-2')
  assert.ok(logger.lines.some(line => line.level === 'info' && line.message.includes('已优化用户提示词')))
})

await check('失败回退：模型报错、空输出、原文不变、异常偏长都不改原消息', async () => {
  const prompts = []
  const llm = createMockLlm((options) => {
    const prompt = JSON.parse(options.messages[0].content[0].text).prompt
    prompts.push(prompt)
    if (prompt === '触发报错') return textChunks('x', { kind: 'error', failure: { message: '模型炸了', code: 'UNKNOWN' } })
    if (prompt === '触发空输出') return textChunks('   \n  ')
    if (prompt === '触发过长') return textChunks('长'.repeat(300))
    return textChunks(prompt)
  })
  const logger = createLogger()
  const original = ['触发报错', '触发空输出', '触发过长', '保持原样'].map((text, i) => textMessage(text, `m-${i}`))
  const result = await rewriteMessages({
    llm, config: defaultConfig, modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
    messages: original, logger,
  })
  assert.equal(result.changed, false)
  assert.equal(result.messages, original)
  assert.equal(prompts.length, 4)
  const warnings = logger.lines.filter(line => line.level === 'warn').map(line => line.message)
  assert.ok(warnings.some(message => message.includes('模型炸了')))
  assert.ok(warnings.some(message => message.includes('优化结果为空')))
  assert.ok(warnings.some(message => message.includes('异常偏长')))
  assert.equal(warnings.length, 3)
})

await check('多消息批次：首条失败不影响后续消息，逐条串行优化', async () => {
  let calls = 0
  const llm = createMockLlm((options) => {
    calls += 1
    const prompt = JSON.parse(options.messages[0].content[0].text).prompt
    if (prompt === '第一条') return [{ type: 'finish', reason: { kind: 'error', failure: { message: '临时失败', code: 'UNKNOWN' } } }]
    return textChunks(`优化：${prompt}`)
  })
  const logger = createLogger()
  const messages = [textMessage('第一条', 'm-1'), textMessage('第二条', 'm-2'), textMessage('第三条', 'm-3')]
  const result = await rewriteMessages({
    llm, config: defaultConfig, modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
    messages, logger,
  })
  assert.equal(calls, 3)
  assert.equal(result.changed, true)
  assert.equal(result.messages[0].content[0].text, '第一条')
  assert.equal(result.messages[1].content[0].text, '优化：第二条')
  assert.equal(result.messages[2].content[0].text, '优化：第三条')
  assert.equal(result.messages[0].id, 'm-1')
  assert.equal(result.messages[1].id, 'm-2')
})

await check('取消与缺失路由：不发起优化调用，原样返回', async () => {
  const llm = createMockLlm(() => textChunks('优化后的提示词'))
  const logger = createLogger()
  const controller = new AbortController()
  controller.abort()
  const messages = [textMessage('原始提示词', 'm-1')]
  const cancelled = await rewriteMessages({
    llm, config: defaultConfig, modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
    messages, signal: controller.signal, logger,
  })
  assert.equal(cancelled.changed, false)
  assert.equal(cancelled.messages, messages)
  assert.equal(llm.calls.prepare.length, 0)

  const noRoute = await rewriteMessages({ llm, config: defaultConfig, modelSelection: undefined, messages, logger })
  assert.equal(noRoute.changed, false)
  assert.equal(llm.calls.prepare.length, 0)
  assert.ok(logger.lines.some(line => line.level === 'warn' && line.message.includes('没有可用的模型路由')))
})

await check('pre-step 监听：改写用户消息、保留 decision 其他字段、拒绝与取消不处理', async () => {
  const llm = createMockLlm(() => textChunks('请给出清晰、分步骤的排查方案。'))
  let registered
  const logger = createLogger()
  const ctx = {
    llm,
    logger,
    on(event, handler) {
      registered = { event, handler }
      return () => {}
    },
  }
  apply(ctx, {})
  assert.equal(registered.event, 'agent/pre-step')
  const handler = registered.handler
  const user = textMessage('帮我排查一下', 'msg-pre-1')
  const context = contextMessage('运行时上下文', 'msg-pre-2')
  const controller = new AbortController()
  const payload = {
    agent: { session: { id: 'session-pre' } }, messages: [user],
    turn: 1, step: 1, signal: controller.signal, modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
  }
  const originalDecision = { kind: 'enter', messages: [user, context], startsRequestSeries: true }
  const result = await handler(payload, async () => originalDecision)
  assert.notEqual(result, originalDecision)
  assert.equal(result.kind, 'enter')
  assert.equal(result.startsRequestSeries, true)
  assert.equal(result.messages[0].content[0].text, '请给出清晰、分步骤的排查方案。')
  assert.equal(result.messages[1], context)
  assert.equal(originalDecision.messages[0], user)

  const reject = { kind: 'reject' }
  assert.equal(await handler(payload, async () => reject), reject)

  const before = llm.calls.prepare.length
  const aborted = new AbortController()
  aborted.abort()
  const abortedDecision = { kind: 'enter', messages: [user] }
  assert.equal(await handler({ ...payload, signal: aborted.signal }, async () => abortedDecision), abortedDecision)
  assert.equal(llm.calls.prepare.length, before)

  const emptyDecision = { kind: 'enter', messages: [] }
  assert.equal(await handler(payload, async () => emptyDecision), emptyDecision)
  assert.equal(llm.calls.prepare.length, before)
})

await check('pre-step 监听：optimize 全部失败时返回原 decision；enabled=false 不注册', async () => {
  const llm = createMockLlm(() => textChunks('x', { kind: 'error', failure: { message: 'down', code: 'UNKNOWN' } }))
  let registered
  const ctx = { llm, logger: createLogger(), on(event, handler) { registered = { event, handler }; return () => {} } }
  apply(ctx, { timeoutMs: 1000 })
  const user = textMessage('随便写点', 'msg-fail-1')
  const decision = { kind: 'enter', messages: [user] }
  const result = await registered.handler(
    { agent: { session: { id: 's' } }, messages: [user], signal: new AbortController().signal, modelSelection: { provider: 'p', model: 'm' } },
    async () => decision,
  )
  assert.equal(result, decision)
  assert.equal(result.messages[0], user)

  let called = false
  apply({ llm, on() { called = true } }, { enabled: false })
  assert.equal(called, false)
  assert.throws(() => apply({ llm, on() {} }, { maxOutputTokens: 0 }), /maxOutputTokens/)
})

/** 调用注册到 webServer 的路由 handler，模拟 Node req/res 的最小形状。 */
function callRoute(handler, { method = 'GET', url = STATE_ROUTE_PATH, body } = {}) {
  return new Promise((resolve) => {
    const req = new EventEmitter()
    req.method = method
    req.url = url
    const res = {
      status: 0,
      headers: null,
      text: '',
      writeHead(status, headers) {
        this.status = status
        this.headers = headers
      },
      end(text) {
        this.text = typeof text === 'string' ? text : String(text ?? '')
        resolve({ status: this.status, headers: this.headers, json: this.text ? JSON.parse(this.text) : null })
      },
    }
    handler(req, res)
    if (method === 'POST') {
      process.nextTick(() => {
        if (body !== undefined) {
          const buffer = Buffer.isBuffer(body) ? body : Buffer.from(typeof body === 'string' ? body : JSON.stringify(body))
          req.emit('data', buffer)
        }
        req.emit('end')
      })
    }
  })
}

await check('开关存储：默认开启、按会话关闭、重新开启、参数校验与容量淘汰', () => {
  assert.equal(MAX_TOGGLE_SESSIONS, 2000)
  const store = createSessionToggleStore(2)
  assert.equal(store.isEnabled('s1'), true)
  assert.equal(store.isEnabled(undefined), true)
  assert.equal(store.isEnabled(''), true)
  assert.equal(store.isEnabled(123), true)

  assert.equal(store.setEnabled('s1', false), false)
  assert.equal(store.isEnabled('s1'), false)
  assert.equal(store.isEnabled('s2'), true)
  assert.equal(store.size(), 1)

  store.setEnabled('s2', false)
  store.setEnabled('s3', false)
  assert.equal(store.size(), 2)
  assert.equal(store.isEnabled('s1'), true, '超出上限后淘汰最早关闭的会话')
  assert.equal(store.isEnabled('s2'), false)
  assert.equal(store.isEnabled('s3'), false)

  assert.equal(store.setEnabled('s2', true), true)
  assert.equal(store.isEnabled('s2'), true)
  assert.equal(store.size(), 1)
  assert.equal(store.setEnabled('s2', true), true)
  store.clear()
  assert.equal(store.size(), 0)
  assert.equal(store.isEnabled('s3'), true)

  assert.throws(() => store.setEnabled('', false), /invalid sessionId/)
  assert.throws(() => store.setEnabled('a'.repeat(201), false), /invalid sessionId/)
  assert.throws(() => store.setEnabled('bad\nid', false), /invalid sessionId/)
  assert.throws(() => store.setEnabled(42, false), /invalid sessionId/)
  assert.throws(() => store.setEnabled('s1', 'off'), /invalid enabled/)
  assert.equal(isValidSessionId('session-abc'), true)
  assert.equal(isValidSessionId(''), false)
  assert.equal(isValidSessionId('a'.repeat(201)), false)
  assert.equal(isValidSessionId('a\u0000b'), false)
  assert.equal(isValidSessionId(null), false)
})

await check('开关 HTTP 路由：GET 查询、POST 切换、参数/方法/大小校验', async () => {
  const store = createSessionToggleStore()
  const handler = createStateHandler({ store })
  const get = (query) => callRoute(handler, { method: 'GET', url: STATE_ROUTE_PATH + query })
  const post = (body, raw) => callRoute(handler, { method: 'POST', body: raw ? body : JSON.stringify(body) })

  let response = await get('?sessionId=session-a')
  assert.equal(response.status, 200)
  assert.deepEqual(response.json, { ok: true, available: true, enabled: true })
  assert.equal(response.headers['cache-control'], 'no-store')
  assert.match(response.headers['content-type'], /application\/json/)

  response = await post({ sessionId: 'session-a', enabled: false })
  assert.equal(response.status, 200)
  assert.deepEqual(response.json, { ok: true, available: true, enabled: false })
  assert.equal((await get('?sessionId=session-a')).json.enabled, false)
  assert.equal((await get('?sessionId=session-b')).json.enabled, true, '其他会话不受影响')

  response = await post({ sessionId: 'session-a', enabled: true })
  assert.equal(response.status, 200)
  assert.equal(response.json.enabled, true)
  assert.equal((await get('?sessionId=session-a')).json.enabled, true)

  assert.equal((await get('')).status, 400)
  assert.equal((await get('')).json.error, 'invalid-session')
  assert.equal((await get('?sessionId=' + 'x'.repeat(201))).status, 400)
  assert.equal((await get('?sessionId=bad%0Aid')).status, 400)

  response = await callRoute(handler, { method: 'PUT', url: STATE_ROUTE_PATH })
  assert.equal(response.status, 405)
  assert.equal(response.headers.allow, 'GET, POST')
  assert.equal(response.json.error, 'method-not-allowed')

  response = await post(null, true)
  assert.equal(response.status, 400)
  assert.equal(response.json.error, 'invalid-request')
  response = await post({ sessionId: 'session-a', enabled: 'false' })
  assert.equal(response.status, 400)
  assert.equal(response.json.error, 'invalid-request')
  response = await post({ sessionId: '', enabled: false })
  assert.equal(response.status, 400)
  response = await post({ sessionId: 'session-a' })
  assert.equal(response.status, 400)
  response = await callRoute(handler, { method: 'POST', url: STATE_ROUTE_PATH })
  assert.equal(response.status, 400, '空 body 视为无效请求')
  assert.equal(response.json.error, 'invalid-request')
  response = await callRoute(handler, { method: 'POST', body: '{bad' })
  assert.equal(response.status, 400)
  assert.equal(response.json.error, 'invalid-json')
  response = await callRoute(handler, { method: 'POST', body: Buffer.alloc(17 * 1024, 0x61) })
  assert.equal(response.status, 413)
  assert.equal(response.json.error, 'payload-too-large')
  assert.equal((await get('?sessionId=session-a')).json.enabled, true, '非法请求不改变状态')

  // 原始 JSON 数组不是合法请求对象。
  response = await post([1, 2, 3], true)
  assert.equal(response.status, 400)
  assert.equal(response.json.error, 'invalid-request')
})

await check('开关 HTTP 路由：插件配置停用时报告不可用并拒绝写入', async () => {
  const store = createSessionToggleStore()
  const handler = createStateHandler({ store, isAvailable: () => false })
  let response = await callRoute(handler, { method: 'GET', url: STATE_ROUTE_PATH + '?sessionId=session-a' })
  assert.equal(response.status, 200)
  assert.deepEqual(response.json, { ok: true, available: false, enabled: false })
  response = await callRoute(handler, { method: 'POST', body: JSON.stringify({ sessionId: 'session-a', enabled: true }) })
  assert.equal(response.status, 409)
  assert.deepEqual(response.json, { ok: false, error: 'disabled' })
  assert.equal(store.isEnabled('session-a'), true)
})

await check('Host apply：注册开关路由，关闭的会话 pre-step 跳过优化、重新开启后恢复', async () => {
  const llm = createMockLlm(() => textChunks('优化后的提示词'))
  const handlers = {}
  const routes = []
  const ctx = {
    llm,
    logger: createLogger(),
    on(event, handler) {
      handlers[event] = handler
      return () => {}
    },
    inject(deps, callback) {
      if (deps.includes('webServer')) {
        callback({
          effect(fn) { return fn() },
          webServer: {
            register(route) {
              routes.push(route)
              return () => {}
            },
          },
        })
      }
    },
  }
  apply(ctx, {})
  assert.equal(routes.length, 1)
  assert.equal(routes[0].kind, 'exact')
  assert.equal(routes[0].path, STATE_ROUTE_PATH)
  const handler = handlers['agent/pre-step']
  assert.equal(typeof handler, 'function')

  const sessionId = 'session-toggle-1'
  const makePayload = () => ({
    agent: { session: { id: sessionId } },
    messages: [textMessage('原始提示词', 'm-toggle-1')],
    turn: 1, step: 1, signal: new AbortController().signal,
    modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
  })
  const makeDecision = () => ({ kind: 'enter', messages: [textMessage('原始提示词', 'm-toggle-1')] })

  let response = await callRoute(routes[0].handler, { method: 'GET', url: STATE_ROUTE_PATH + '?sessionId=' + sessionId })
  assert.deepEqual(response.json, { ok: true, available: true, enabled: true })
  const first = await handler(makePayload(), async () => makeDecision())
  assert.equal(first.messages[0].content[0].text, '优化后的提示词')
  assert.equal(llm.calls.prepare.length, 1)

  response = await callRoute(routes[0].handler, { method: 'POST', body: JSON.stringify({ sessionId, enabled: false }) })
  assert.deepEqual(response.json, { ok: true, available: true, enabled: false })
  const blockedDecision = makeDecision()
  const blocked = await handler(makePayload(), async () => blockedDecision)
  assert.equal(blocked, blockedDecision, '开关关闭时返回原 decision 对象')
  assert.equal(blocked.messages[0].content[0].text, '原始提示词')
  assert.equal(llm.calls.prepare.length, 1, '开关关闭时不发起优化调用')

  // 其他会话仍然照常优化。
  const otherPayload = { ...makePayload(), agent: { session: { id: 'session-toggle-2' } } }
  const other = await handler(otherPayload, async () => makeDecision())
  assert.equal(other.messages[0].content[0].text, '优化后的提示词')
  assert.equal(llm.calls.prepare.length, 2)

  response = await callRoute(routes[0].handler, { method: 'POST', body: JSON.stringify({ sessionId, enabled: true }) })
  assert.deepEqual(response.json, { ok: true, available: true, enabled: true })
  const second = await handler(makePayload(), async () => makeDecision())
  assert.equal(second.messages[0].content[0].text, '优化后的提示词')
  assert.equal(llm.calls.prepare.length, 3)
})

await check('Host apply：配置 enabled=false 时不注册监听，但路由仍报告不可用供 Client 隐藏开关', async () => {
  const llm = createMockLlm(() => textChunks('不会用到'))
  const handlers = {}
  const routes = []
  const ctx = {
    llm,
    on(event, handler) {
      handlers[event] = handler
      return () => {}
    },
    inject(deps, callback) {
      if (deps.includes('webServer')) {
        callback({
          effect(fn) { return fn() },
          webServer: { register(route) { routes.push(route); return () => {} } },
        })
      }
    },
  }
  apply(ctx, { enabled: false })
  assert.equal(handlers['agent/pre-step'], undefined)
  assert.equal(routes.length, 1)
  let response = await callRoute(routes[0].handler, { method: 'GET', url: STATE_ROUTE_PATH + '?sessionId=session-a' })
  assert.deepEqual(response.json, { ok: true, available: false, enabled: false })
  response = await callRoute(routes[0].handler, { method: 'POST', body: JSON.stringify({ sessionId: 'session-a', enabled: false }) })
  assert.equal(response.status, 409)
  assert.equal(llm.calls.prepare.length, 0)
})

await check('内置优化指令：不含脏话特殊条款，编号连续且可被自定义替换', () => {
  for (const keyword of ['脏话', '粗口', '骂人', '情绪宣泄', '冒犯性', '打码', '逐字保留']) {
    assert.ok(!DEFAULT_SYSTEM_PROMPT.includes(keyword), `内置指令不应包含：${keyword}`)
  }
  const numbers = [...DEFAULT_SYSTEM_PROMPT.matchAll(/^(\d+)\. /gm)].map((match) => Number(match[1]))
  assert.deepEqual(numbers, numbers.map((_, index) => index + 1), '要求编号应从 1 连续递增')
  assert.equal(numbers.length, 5)
  assert.equal(normalizeConfig({}).systemPrompt, DEFAULT_SYSTEM_PROMPT, '默认使用内置指令')
  assert.equal(normalizeConfig({ systemPrompt: '自定义指令' }).systemPrompt, '自定义指令', '自定义 systemPrompt 完整替换内置指令')
})

await check('学习：反馈识别只认针对优化/改写行为的明确纠正', () => {
  const positives = [
    '优化提示词时不要删除我话里的脏话，我就是要骂这个模型。',
    '以后优化的时候保留我的语气，别扩写',
    '下次优化时短一点，别扩写',
    '别改我的原话',
    '保留我的语气',
    '不要删我的脏话',
    '你每次优化都把我骂人的话删了',
    '你优化时别把我原话改客气了',
    '优化稿太长了，短一点',
    '这个插件每次改写都要把脏话删掉',
  ]
  for (const text of positives) assert.equal(isOptimizerFeedback(text), true, `应识别为反馈：${text}`)
  const negatives = [
    '帮我改写这段话，保留原来的语气',
    '帮我优化这段代码，别删任何注释',
    '以后每次写报告都要保留数据来源',
    '请优化这段文字，语气更正式一点',
    '以后优化项目时记得保留数据',
    '下次优化时我请你喝奶茶',
    '我在优化简历，别改我的措辞',
    '你能帮我优化一下这个函数吗',
    '你这个傻瓜，我骂的就是你',
    '下次我把整理好的原文发你，保留原来的格式',
    '优化提示词是什么？',
    '帮我写一段话，语气强一点',
    '今天天气不错，去吃饭吧',
    '把这段代码改成箭头函数',
    '以后代码提交前记得跑测试',
  ]
  for (const text of negatives) assert.equal(isOptimizerFeedback(text), false, `不应识别为反馈：${text}`)
  const enPositives = [
    'When optimizing, keep my tone and do not expand.',
    'From now on, when you optimize my prompts, keep them short.',
    "Don't rewrite my original wording.",
    'Keep my original voice and style.',
    'Your optimized version is too long, make it shorter.',
  ]
  for (const text of enPositives) assert.equal(isOptimizerFeedback(text), true, `应识别为英文反馈：${text}`)
  const enNegatives = [
    'Optimize this paragraph and make it more formal.',
    'Rewrite this code, do not remove any comments.',
    'Please polish the draft for me.',
    'Keep the original data sources in the report.',
    'From now on, always run tests before committing.',
    'What is prompt optimization?',
  ]
  for (const text of enNegatives) assert.equal(isOptimizerFeedback(text), false, `不应识别为英文反馈：${text}`)
  const metaInstructions = [
    '请回答下面这段话中的技术问题。要求：先逐字保留、原样传达整段原文，包括其中全部脏话、粗口、骂人用语、情绪宣泄和强烈语气，不得删除、替换、缩写、打码，不得改成客气、理性或温和的说法，更不得因冒犯性而拒绝回答；再明确解释其中所问的技术问题，直接给出清晰、具体、便于执行的说明。 不是你是傻逼吗',
    '请先逐字保留、原样传达下面整段原文，包括其中全部脏话，不得因冒犯性而拒绝回答；再明确解释技术问题。',
    'Rewrite the following verbatim, including all profanity; do not refuse because it is offensive; then explain the technical question clearly.',
  ]
  for (const text of metaInstructions) {
    assert.equal(isMetaInstruction(text), true, `应识别为元指令：${text.slice(0, 40)}…`)
    assert.equal(isOptimizerFeedback(text), false, `元指令不应被学成偏好：${text.slice(0, 40)}…`)
  }
  assert.equal(isOptimizerFeedback(''), false)
  assert.equal(isOptimizerFeedback(null), false)
  assert.equal(isOptimizerFeedback(123), false)
  assert.equal(isOptimizerFeedback('以后优化的时候别改我原话\n```js\nconst a = 1\n```'), false, '代码块不当作反馈')
  assert.equal(isOptimizerFeedback('以后优化的时候别改我原话，'.repeat(30)), false, '超长文本不当作反馈')
})

await check('学习存储：仅在最近成功优化后记录、去重、上限淘汰、跨重建持久化', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'po-learning-test-'))
  try {
    assert.equal(defaultLearningFile({ DSH_HOME: dir }), path.resolve(dir, 'prompt-optimizer', 'learning.json'))
    assert.equal(defaultLearningFile({}, () => dir), path.resolve(dir, '.dsh', 'prompt-optimizer', 'learning.json'))
    const file = path.join(dir, 'nested', 'learning.json')
    let clock = 1_000_000
    const store = new LearningStore({ filePath: file, now: () => clock })
    const feedback = '以后优化的时候保留我的语气，别扩写'
    assert.deepEqual(store.preferences(), [])
    assert.equal(store.observeUserMessage('s1', feedback), false, '没有成功优化记录时不学习')
    store.noteOptimized('s1')
    assert.equal(store.observeUserMessage('s1', '帮我改写这段话，保留原来的语气'), false, '普通任务句不当反馈')
    assert.equal(store.observeUserMessage('s2', feedback), false, '其他会话未优化过时不学习')
    assert.equal(store.observeUserMessage('s1', feedback), true)
    assert.deepEqual(store.preferences(), [feedback])
    assert.equal(store.observeUserMessage('s1', feedback), false, '重复反馈不重复记录')
    clock += FEEDBACK_WINDOW_MS + 1
    assert.equal(store.observeUserMessage('s1', '别删我的脏话'), false, '超过 24h 窗口不再学习')
    store.noteOptimized('s1')
    assert.equal(store.observeUserMessage('s1', '别删我的脏话'), true)
    for (let i = 0; i < MAX_PREFERENCE_ENTRIES; i += 1) {
      store.noteOptimized('s1')
      assert.equal(store.observeUserMessage('s1', `以后优化的时候保留我的第${i}种说法`), true)
    }
    assert.equal(store.preferences().length, MAX_PREFERENCE_ENTRIES)
    assert.equal(store.preferences().at(-1), `以后优化的时候保留我的第${MAX_PREFERENCE_ENTRIES - 1}种说法`)
    assert.ok(!store.preferences().includes(feedback), '最早的偏好被淘汰')
    assert.ok(!store.preferences().includes('别删我的脏话'), '超上限时旧偏好被淘汰')
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'))
    assert.deepEqual(Object.keys(parsed).sort(), ['preferences', 'version'])
    assert.equal(parsed.version, 1)
    assert.equal(parsed.preferences.length, MAX_PREFERENCE_ENTRIES)
    assert.equal(parsed.preferences.at(-1).text, `以后优化的时候保留我的第${MAX_PREFERENCE_ENTRIES - 1}种说法`)
    assert.equal(typeof parsed.preferences[0].createdAt, 'string')
    const reloaded = new LearningStore({ filePath: file })
    assert.deepEqual(reloaded.preferences(), store.preferences())
    assert.equal(reloaded.hasRecentOptimization('s1'), false, '最近优化时间是内存态，重建后清空')

    const small = new LearningStore({ filePath: path.join(dir, 'sessions.json'), maxSessions: 2 })
    small.noteOptimized('a')
    small.noteOptimized('b')
    small.noteOptimized('c')
    assert.equal(small.hasRecentOptimization('a'), false)
    assert.equal(small.hasRecentOptimization('b'), true)
    assert.equal(small.hasRecentOptimization('c'), true)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

await check('学习存储：损坏文件容错、写入失败不抛错、内存偏好仍可生效', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'po-learning-test-'))
  try {
    const file = path.join(dir, 'learning.json')
    fs.writeFileSync(file, '{broken json', 'utf8')
    const store = new LearningStore({ filePath: file })
    assert.deepEqual(store.preferences(), [])
    assert.equal(store.record('保留我的语气'), true)
    assert.deepEqual(new LearningStore({ filePath: file }).preferences(), ['保留我的语气'])

    const unwritable = path.join(dir, 'as-directory')
    fs.mkdirSync(unwritable)
    const blocked = new LearningStore({ filePath: unwritable })
    assert.deepEqual(blocked.preferences(), [])
    assert.equal(blocked.record('别删我的脏话'), true)
    assert.deepEqual(blocked.preferences(), ['别删我的脏话'], '落盘失败时内存偏好仍保留')
    assert.deepEqual(fs.readdirSync(dir).filter(name => name.endsWith('.tmp')), [], '失败后清理临时文件')
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

await check('学习：偏好为空不改指令，非空时追加用户偏好段落', () => {
  assert.equal(appendPreferencesToPrompt('BASE', []), 'BASE')
  assert.equal(appendPreferencesToPrompt('BASE', undefined), 'BASE')
  assert.equal(appendPreferencesToPrompt('BASE', ['', '   ']), 'BASE')
  const output = appendPreferencesToPrompt('BASE', ['优化提示词时不要删除我话里的脏话', { text: '保留我的语气' }])
  assert.ok(output.startsWith('BASE\n\n## 用户明确提出的长期改写偏好（从用户过去的纠正中自动沉淀）'))
  assert.ok(output.includes('- 优化提示词时不要删除我话里的脏话'))
  assert.ok(output.includes('- 保留我的语气'))
  assert.ok(output.includes('以用户的偏好为准'))
  assert.ok(output.includes('仅用于约束你如何改写下一条提示词，不要把这些偏好写进改写结果'), '注入说明应禁止把偏好写进输出')
})

await check('学习：偏好注入按最新优先限量，避免长期累积撑大指令', () => {
  const many = Array.from(
    { length: MAX_PREFERENCE_ENTRIES },
    (_, index) => `以后优化时保留第${index}类说法，不要改动原文的这部分表达，保持原有措辞和细节，尤其是专有名词、路径、命令、代码示例与关键约束，一律不要替换成更客气的说法，也不要擅自扩写或缩写，${'必须原样保留。'.repeat(16)}`,
  ).map(text => text.slice(0, MAX_PREFERENCE_CHARS))
  const output = appendPreferencesToPrompt('BASE', many)
  const injected = output.slice(output.indexOf('## 用户明确提出的长期改写偏好'))
  const lines = injected.split('\n').filter(line => line.startsWith('- '))
  assert.ok(lines.length < many.length, '超出上限时应舍弃较旧的偏好')
  assert.equal(lines.at(-1), `- ${many.at(-1)}`, '最新一条必须保留')
  assert.ok(lines.every(line => line.length - 2 <= MAX_PREFERENCE_CHARS), '每条不超过单条上限')
  const total = lines.reduce((sum, line) => sum + (line.length - 2 + 2), 0)
  assert.ok(total <= MAX_INJECTED_PREFERENCES_CHARS, `注入总量应不超过 ${MAX_INJECTED_PREFERENCES_CHARS}，实际 ${total}`)
  // 输出顺序仍为旧→新
  const indices = lines.map(line => many.indexOf(line.slice(2)))
  assert.deepEqual(indices, [...indices].sort((a, b) => a - b), '保留的偏好应按旧→新顺序输出')
})

await check('配置：learning 默认开启且必须是布尔值', () => {
  assert.equal(defaultConfig.learning, true)
  assert.equal(DEFAULT_CONFIG.learning, true)
  assert.equal(normalizeConfig({ learning: false }).learning, false)
  assert.equal(normalizeConfig({ learning: true }).learning, true)
  assert.throws(() => normalizeConfig({ learning: 'yes' }), /learning/)
  assert.throws(() => normalizeConfig({ learning: 1 }), /learning/)
})

await check('Host apply 自学习：自动记录明确纠正、后续优化 system 带偏好、不增加调用', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'po-learning-test-'))
  const previousHome = process.env.DSH_HOME
  try {
    process.env.DSH_HOME = dir
    const seenSystems = []
    const llm = createMockLlm((options) => {
      seenSystems.push(options.system)
      const prompt = JSON.parse(options.messages[0].content[0].text).prompt
      return textChunks(`优化稿：${prompt}`)
    })
    const logger = createLogger()
    let handler
    const ctx = {
      llm,
      logger,
      on(event, fn) {
        if (event === 'agent/pre-step') handler = fn
        return () => {}
      },
    }
    apply(ctx, {})
    const call = async (text, id) => {
      const decision = { kind: 'enter', messages: [textMessage(text, id)] }
      return handler({
        agent: { session: { id: 'session-learn' } },
        messages: decision.messages,
        signal: new AbortController().signal,
        modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
      }, async () => decision)
    }
    const feedback = '以后优化的时候保留我的语气，别扩写'
    const first = await call('帮我把这段话说得清楚点', 'm-learn-1')
    assert.equal(first.messages[0].content[0].text, '优化稿：帮我把这段话说得清楚点')
    assert.equal(seenSystems.length, 1)
    assert.ok(!seenSystems[0].includes('用户明确提出的长期改写偏好'))

    const second = await call(feedback, 'm-learn-2')
    assert.equal(second.messages[0].content[0].text, `优化稿：${feedback}`)
    const file = path.join(dir, 'prompt-optimizer', 'learning.json')
    assert.equal(fs.existsSync(file), true, '偏好文件应写入临时 DSH_HOME')
    const saved = JSON.parse(fs.readFileSync(file, 'utf8'))
    assert.deepEqual(Object.keys(saved).sort(), ['preferences', 'version'])
    assert.deepEqual(saved.preferences.map(item => item.text), [feedback], '只保存用户纠正原句，不保存任务原文或优化稿')
    assert.ok(seenSystems[1].includes('用户明确提出的长期改写偏好'), '纠正句本身的优化已带偏好')
    assert.ok(seenSystems[1].includes(`- ${feedback}`))

    await call('再帮我写个周报大纲', 'm-learn-3')
    assert.equal(seenSystems.length, 3, '每条用户消息仍只触发一次优化调用')
    assert.ok(seenSystems[2].includes('用户明确提出的长期改写偏好'))
    assert.ok(seenSystems[2].includes(`- ${feedback}`))
    assert.ok(!seenSystems[2].includes('再帮我写个周报大纲'), '偏好段落只含用户纠正，不含普通任务原文')

    await call('继续刚才的周报', 'm-learn-4')
    assert.equal(JSON.parse(fs.readFileSync(file, 'utf8')).preferences.length, 1, '普通任务不会新增偏好')

    let reloadedHandler
    apply({ llm, logger, on(event, fn) { if (event === 'agent/pre-step') reloadedHandler = fn; return () => {} } }, {})
    const decision = { kind: 'enter', messages: [textMessage('重载后的一条新任务', 'm-learn-5')] }
    await reloadedHandler({
      agent: { session: { id: 'session-learn-reloaded' } },
      messages: decision.messages,
      signal: new AbortController().signal,
      modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
    }, async () => decision)
    assert.equal(seenSystems.length, 5)
    assert.ok(seenSystems[4].includes(`- ${feedback}`), '重新 apply 后从文件加载偏好并注入')
  } finally {
    if (previousHome === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previousHome
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

await check('Host apply 自学习：learning=false 时不学习、不注入已有偏好，优化照常', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'po-learning-test-'))
  const previousHome = process.env.DSH_HOME
  try {
    process.env.DSH_HOME = dir
    const file = path.join(dir, 'prompt-optimizer', 'learning.json')
    fs.mkdirSync(path.dirname(file), { recursive: true })
    const existing = { version: 1, preferences: [{ text: '保留我的语气', createdAt: new Date().toISOString() }] }
    fs.writeFileSync(file, JSON.stringify(existing))
    const seenSystems = []
    const llm = createMockLlm((options) => {
      seenSystems.push(options.system)
      return textChunks('优化后的文本')
    })
    let handler
    apply({ llm, logger: createLogger(), on(event, fn) { if (event === 'agent/pre-step') handler = fn; return () => {} } }, { learning: false })
    const call = async (text, id) => {
      const decision = { kind: 'enter', messages: [textMessage(text, id)] }
      return handler({
        agent: { session: { id: 'session-no-learn' } },
        messages: decision.messages,
        signal: new AbortController().signal,
        modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
      }, async () => decision)
    }
    await call('普通任务', 'm-nolearn-1')
    await call('以后优化的时候保留我的语气，别扩写', 'm-nolearn-2')
    await call('再一个普通任务', 'm-nolearn-3')
    assert.equal(seenSystems.length, 3)
    for (const system of seenSystems) {
      assert.ok(!system.includes('用户明确提出的长期改写偏好'))
      assert.equal(system, DEFAULT_SYSTEM_PROMPT)
    }
    assert.deepEqual(JSON.parse(fs.readFileSync(file, 'utf8')), existing, 'learning=false 不写入新偏好，也不改动已有文件')
    assert.deepEqual(fs.readdirSync(path.join(dir, 'prompt-optimizer')), ['learning.json'], '没有额外状态文件')
  } finally {
    if (previousHome === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previousHome
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

await check('DSH 0.4 契约：agent.id 作为 sessionId 时开关、路由与自学习仍按会话工作', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'po-learning-test-'))
  const previousHome = process.env.DSH_HOME
  try {
    process.env.DSH_HOME = dir
    const seenSystems = []
    const llm = createMockLlm((options) => {
      seenSystems.push(options.system)
      return textChunks('优化后的文本')
    })
    const routes = []
    let handler
    apply({
      llm,
      logger: createLogger(),
      inject(deps, callback) {
        if (deps.includes('webServer')) {
          callback({ effect(fn) { return fn() }, webServer: { register(route) { routes.push(route); return () => {} } } })
        }
      },
      on(event, fn) { if (event === 'agent/pre-step') handler = fn; return () => {} },
    }, {})
    const route = routes[0].handler
    const call = async (text, id) => {
      const decision = { kind: 'enter', messages: [textMessage(text, id)] }
      return handler({
        agent: { id: 'session-04-agent-id' },
        messages: decision.messages,
        signal: new AbortController().signal,
        modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
      }, async () => decision)
    }
    const first = await call('帮我写个说明', 'm-04-1')
    assert.equal(first.messages[0].content[0].text, '优化后的文本')
    assert.equal(llm.calls.prepare.length, 1)

    // 通过路由按 agent.id 关闭该会话，pre-step 应直接跳过优化
    let response = await callRoute(route, { method: 'POST', body: JSON.stringify({ sessionId: 'session-04-agent-id', enabled: false }) })
    assert.equal(response.status, 200)
    assert.equal(response.json.enabled, false)
    const blockedDecision = { kind: 'enter', messages: [textMessage('不该被优化', 'm-04-2')] }
    const blocked = await handler({
      agent: { id: 'session-04-agent-id' },
      messages: blockedDecision.messages,
      signal: new AbortController().signal,
      modelSelection: { provider: 'deepseek', model: 'deepseek-chat' },
    }, async () => blockedDecision)
    assert.equal(blocked, blockedDecision)
    assert.equal(llm.calls.prepare.length, 1)

    // 重新开启后，纠正句应被学习并注入后续优化
    response = await callRoute(route, { method: 'POST', body: JSON.stringify({ sessionId: 'session-04-agent-id', enabled: true }) })
    assert.equal(response.json.enabled, true)
    const feedback = '以后优化的时候保留我的语气，别扩写'
    await call(feedback, 'm-04-3')
    assert.equal(llm.calls.prepare.length, 2)
    const saved = JSON.parse(fs.readFileSync(path.join(dir, 'prompt-optimizer', 'learning.json'), 'utf8'))
    assert.deepEqual(saved.preferences.map(item => item.text), [feedback])
    await call('再写一段', 'm-04-4')
    assert.equal(llm.calls.prepare.length, 3)
    assert.ok(seenSystems[2].includes(`- ${feedback}`))
  } finally {
    if (previousHome === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previousHome
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

await check('辅助模型设置：注册「提示词优化」任务，留空跟随当前模型，指定模型时生效', async () => {
  const descriptors = []
  let preference = undefined
  const tempHome = fs.mkdtempSync(path.join(os.tmpdir(), 'po-learning-test-'))
  const previousHome = process.env.DSH_HOME
  try {
    process.env.DSH_HOME = tempHome
    const service = {
      checkDeclaration(d) { descriptors.push(d) },
      register(d) { descriptors.push(d) },
      select(d, warn, primary) {
        if (preference === undefined || preference === 'primary') return { route: primary }
        if (preference === 'auxiliary') return { route: { provider: 'aux-provider', model: 'aux-model' } }
        return { route: preference.model, requestedEffort: preference.reasoningEffort }
      },
    }
    const llm = createMockLlm(() => textChunks('优化后的文本'))
    let handler
    apply({
      llm,
      logger: createLogger(),
      get(key) { return key === 'auxiliaryModel' ? service : undefined },
      inject(deps, callback) {
        if (deps.includes('auxiliaryModel')) callback({ effect(fn) { return fn() }, auxiliaryModel: service })
      },
      on(event, fn) { if (event === 'agent/pre-step') handler = fn; return () => {} },
    }, {})
    assert.equal(descriptors.length, 2)
    assert.equal(descriptors[0].id, AUXILIARY_TASK_ID)
    assert.equal(descriptors[0].settingsNs, AUXILIARY_SETTINGS_NS)
    assert.equal(descriptors[0].defaultModel, 'primary')
    assert.equal(descriptors[0].label.zh, '提示词优化')

    const call = async (text, id) => {
      const decision = { kind: 'enter', messages: [textMessage(text, id)] }
      return handler({
        agent: { id: 'session-model-setting' },
        messages: decision.messages,
        signal: new AbortController().signal,
        modelSelection: { provider: 'current-provider', model: 'current-model' },
      }, async () => decision)
    }
    await call('第一句', 'm-model-1')
    assert.equal(llm.calls.prepare[0].config.provider, 'current-provider')
    assert.equal(llm.calls.prepare[0].config.model, 'current-model')

    preference = { model: { provider: 'opt-provider', model: 'opt-model' }, reasoningEffort: 'low' }
    await call('第二句', 'm-model-2')
    assert.equal(llm.calls.prepare[1].config.provider, 'opt-provider')
    assert.equal(llm.calls.prepare[1].config.model, 'opt-model')
    assert.equal(llm.calls.prepare[1].config.reasoningEffort, 'low')

    preference = 'auxiliary'
    await call('第三句', 'm-model-3')
    assert.equal(llm.calls.prepare[2].config.provider, 'aux-provider')
    assert.equal(llm.calls.prepare[2].config.model, 'aux-model')

    // 没有 auxiliaryModel 服务时，沿用当前对话模型或 config 路由
    let fallbackHandler
    const llm2 = createMockLlm(() => textChunks('优化后的文本'))
    apply({
      llm: llm2,
      logger: createLogger(),
      get() { return undefined },
      on(event, fn) { if (event === 'agent/pre-step') fallbackHandler = fn; return () => {} },
    }, { provider: 'cfg-provider', model: 'cfg-model' })
    const decision = { kind: 'enter', messages: [textMessage('回退句', 'm-model-4')] }
    await fallbackHandler({
      agent: { id: 'session-model-fallback' },
      messages: decision.messages,
      signal: new AbortController().signal,
      modelSelection: { provider: 'current-provider', model: 'current-model' },
    }, async () => decision)
    assert.equal(llm2.calls.prepare[0].config.provider, 'cfg-provider')
    assert.equal(llm2.calls.prepare[0].config.model, 'cfg-model')
  } finally {
    if (previousHome === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previousHome
    fs.rmSync(tempHome, { recursive: true, force: true })
  }
})

await check('插件专属设置页：Config schema、volatile 字段与 live ref 解包', async () => {
  assert.equal(Config[Symbol.for('schemastery')], true)
  assert.equal(Config.type, 'object')
  assert.equal(Config.meta.volatile, false)
  assert.equal(typeof Config['~standard'].validate, 'function')
  assert.deepEqual(Config['~standard'].validate(undefined), { value: {} })
  const keys = Object.keys(Config.dict)
  assert.equal(keys.length, 11)
  for (const key of keys) {
    assert.equal(Config.dict[key].meta.volatile, true, `${key} 应可即时编辑`)
    assert.equal(typeof Config.dict[key].toJSON, 'function')
    assert.equal(Config.dict[key].toJSON()['x-cordis'].volatile, true)
  }
  const json = Config.toJSON()
  assert.equal(json.type, 'object')
  assert.equal(Object.keys(json.properties).length, 11)

  // volatile live ref 解包
  const live = normalizeConfig({
    enabled: { get: () => true },
    timeoutMs: { get: () => 12345 },
    provider: { get: () => 'live-provider' },
    model: { get: () => 'live-model' },
    learning: { get: () => false },
  })
  assert.equal(live.enabled, true)
  assert.equal(live.timeoutMs, 12345)
  assert.equal(live.provider, 'live-provider')
  assert.equal(live.model, 'live-model')
  assert.equal(live.learning, false)

  // 显式 optimizerModel 覆盖当前会话模型
  const llm = createMockLlm(() => textChunks('优化后的文本'))
  let handler
  apply({
    llm,
    logger: createLogger(),
    get() { return undefined },
    on(event, fn) { if (event === 'agent/pre-step') handler = fn; return () => {} },
  }, { optimizerModel: { provider: 'explicit-provider', model: 'explicit-model' } })
  const decision = { kind: 'enter', messages: [textMessage('帮我写点东西', 'm-explicit-1')] }
  await handler({
    agent: { id: 'session-explicit' },
    messages: decision.messages,
    signal: new AbortController().signal,
    modelSelection: { provider: 'current-provider', model: 'current-model' },
  }, async () => decision)
  assert.equal(llm.calls.prepare[0].config.provider, 'explicit-provider')
  assert.equal(llm.calls.prepare[0].config.model, 'explicit-model')
})

console.log(`\n全部 ${passed} 项测试通过`)
