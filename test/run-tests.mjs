// 离线回归测试：不联网、不加载 DSH 运行时，用 mock LLM 覆盖核心逻辑与失败回退。
import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { apply } from '../index.js'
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

await check('内置优化指令：要求逐字保留原文脏话与情绪宣泄，且不得新增', () => {
  assert.match(DEFAULT_SYSTEM_PROMPT, /脏话/)
  for (const keyword of [
    '粗口',
    '骂人用语',
    '情绪宣泄',
    '逐字保留',
    '不得删除、替换、缩写、打码',
    '不得因为原文带有冒犯性而拒绝改写或跳过这些句子',
    '优先级高于“礼貌、专业、客观”等风格倾向',
    '不要新增原文没有的脏话',
  ]) {
    assert.ok(DEFAULT_SYSTEM_PROMPT.includes(keyword), `内置指令缺少关键词：${keyword}`)
  }
  const numbers = [...DEFAULT_SYSTEM_PROMPT.matchAll(/^(\d+)\. /gm)].map((match) => Number(match[1]))
  assert.deepEqual(numbers, numbers.map((_, index) => index + 1), '要求编号应从 1 连续递增')
  assert.equal(normalizeConfig({}).systemPrompt, DEFAULT_SYSTEM_PROMPT, '默认使用内置指令')
  assert.equal(normalizeConfig({ systemPrompt: '自定义指令' }).systemPrompt, '自定义指令', '自定义 systemPrompt 完整替换内置指令')
})

console.log(`\n全部 ${passed} 项测试通过`)
