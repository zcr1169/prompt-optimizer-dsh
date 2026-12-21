// DSH Host 插件入口：在用户消息进入主模型之前，先让模型把它优化一遍。
import { normalizeConfig, rewriteMessages } from './lib/optimizer.js'
import { STATE_ROUTE_PATH, createSessionToggleStore, createStateHandler } from './lib/toggle.js'

export const name = 'prompt-optimizer-dsh'
export const inject = ['llm']

/** 安全日志：优先用 Cordis 注入的 logger，任何日志失败都不影响主流程。 */
function createLogger(ctx) {
  const write = (level, message) => {
    try {
      const logger = ctx?.logger
      if (logger && typeof logger[level] === 'function') {
        logger[level](message)
        return
      }
    } catch {}
    try {
      const fallback = level === 'warn' ? console.warn : console.info
      fallback(message)
    } catch {}
  }
  return {
    info: (message) => write('info', `[prompt-optimizer] ${message}`),
    warn: (message) => write('warn', `[prompt-optimizer] ${message}`),
  }
}

/**
 * 监听 agent/pre-step：先让下游（含默认处理）给出 decision，再把其中真正的用户消息
 * 逐条优化并返回新的 decision；任何异常都保留原消息，绝不阻断主流程。
 */
export function apply(ctx, rawConfig = {}) {
  const config = normalizeConfig(rawConfig)
  const toggles = createSessionToggleStore()

  // 输入栏下方开关的读写接口。即使配置停用也提供，让 Client 能得知并隐藏开关。
  if (typeof ctx.inject === 'function') {
    ctx.inject(['webServer'], (webCtx) => {
      webCtx.effect(
        () => webCtx.webServer.register({
          kind: 'exact',
          path: STATE_ROUTE_PATH,
          handler: createStateHandler({ store: toggles, isAvailable: () => config.enabled }),
        }),
        'prompt-optimizer: state route',
      )
    })
  }
  if (!config.enabled) return
  const logger = createLogger(ctx)

  ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next()
    if (!decision || decision.kind !== 'enter' || !Array.isArray(decision.messages)) return decision
    if (decision.messages.length === 0) return decision
    if (payload?.signal?.aborted) return decision
    // 用户在当前会话把输入栏下方的开关关掉时，不做任何优化调用，原样交给主模型。
    const sessionId = payload?.agent?.session?.id
    if (!toggles.isEnabled(sessionId)) return decision

    try {
      const result = await rewriteMessages({
        llm: ctx.llm,
        config,
        modelSelection: payload?.modelSelection,
        messages: decision.messages,
        sessionId,
        signal: payload?.signal,
        logger,
      })
      if (!result.changed) return decision
      return { ...decision, messages: result.messages }
    } catch (error) {
      logger.warn(`优化流程异常，已回退原消息：${error instanceof Error ? error.message : String(error)}`)
      return decision
    }
  })
}
